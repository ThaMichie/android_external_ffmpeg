/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include <math.h>

#include "libavutil/common.h"

#include "envideo_rc.h"

static double rc_qstep(const FFEnvideoRCConfig *cfg, int q)
{
    return cfg->qstep_tab ? cfg->qstep_tab[q] : pow(2.0, (q - 4) / 6.0);
}

static int rc_q_count(const FFEnvideoRCConfig *cfg)
{
    return cfg->qstep_tab ? cfg->q_count : 52;
}

/*
 * The rate control reasons in "log steps": 6 x log2 of the quantiser step, so one unit is one
 * H.264 QP (step x 2^(1/6)) whatever the codec's quantiser index. For H.264 it is QP - 4.
 */
static double rc_logstep(const FFEnvideoRCConfig *cfg, int q)
{
    return 6.0 * log2(rc_qstep(cfg, q));
}

/* the index in [lo, hi] whose log step is nearest to l (the lowest index on a tie) */
static int rc_q_nearest(const FFEnvideoRCConfig *cfg, double l, int lo, int hi)
{
    int q, best = lo;
    for (q = lo + 1; q <= hi; q++)
        if (fabs(rc_logstep(cfg, q) - l) < fabs(rc_logstep(cfg, best) - l))
            best = q;
    return best;
}

void ff_envideo_rc_params(const FFEnvideoRCConfig *cfg, double *drain, double *buf)
{
    *drain = cfg->bitrate / cfg->fps;
    *buf   = cfg->buffer_size > 0 ? cfg->buffer_size : cfg->bitrate;   /* default 1 s */
    /*
     * Constant bitrate: no 1 s window may carry more than 15 % over the target (CDD 5.2; CTS
     * VideoEncoderTargetBitrateTest checks every sliding 1 s window). A window can exceed the
     * target by as much as the buffer fills up in it (at most 90 % of the buffer here), so
     * model a buffer of 0.16 s of the bitrate, whatever larger one the caller allows.
     */
    if (cfg->mode == FF_ENVIDEO_RC_CBR || cfg->mode == FF_ENVIDEO_RC_CBR_FD)
        *buf = FFMIN(*buf, 0.16 * cfg->bitrate);
}

void ff_envideo_rc_init(FFEnvideoRC *rc, const FFEnvideoRCConfig *cfg, int pixels)
{
    double drain, buf;

    /*
     * Complexity (bits x qstep) per pixel guessed for the first pictures: too low and the
     * first IDR overflows the buffer (run rctrace-base, 1080p noisy texture: the first IDR
     * measured 9.0 per pixel against a guess of 4.0 and took 1.84 Mbit for a 0.82 Mbit
     * budget); too high costs one IDR some quality. The first IDR's QP thus follows from the
     * bitrate per pixel. P pictures take theirs from the first I picture (see
     * ff_envideo_rc_done()).
     */
    rc->c[0]    = 10.0 * pixels;
    rc->c[1]    = 1.0 * pixels;
    rc->seen[0] = rc->seen[1] = 0;
    rc->qp[0]   = rc->qp[1]   = -1;
    rc->pending = 0;
    ff_envideo_rc_params(cfg, &drain, &buf);
    rc->buf = buf;
    /*
     * The decoder starts once its buffer is as full as the client says, else 90 % full (the
     * usual HRD initial delay, as x264 and libavcodec's rate control start): the encoder-side
     * buffer holds 10 %. VBR steers toward a half-full buffer, so it starts there: from 10 %
     * it took the difference as credit and spent it in the first second (replay of a 360p
     * VBR run: first 1 s window 1.35x instead of 1.19x, 10 s mean 1.04x instead of 1.00x).
     */
    rc->fill = cfg->initial_occupancy > 0 ? FFMAX(0, buf - cfg->initial_occupancy) :
               (cfg->mode == FF_ENVIDEO_RC_VBR ? 0.5 : 0.1) * buf;
}

/*
 * Budget: the GOP's bits spread over its pictures, I pictures weighted by the measured I/P
 * complexity ratio; scaled toward a half-full buffer (gently for VBR) and capped so the
 * buffer stays below 90 %.
 */
int ff_envideo_rc_choose_qp(FFEnvideoRC *rc, const FFEnvideoRCConfig *cfg, int is_p,
                            double *expected)
{
    int t = !!is_p, n = rc_q_count(cfg);
    int qmin = cfg->qmin > 0 ? cfg->qmin : cfg->qstep_tab ? 0 : 10;
    int qmax = cfg->qmax > 0 && cfg->qmax < n ? cfg->qmax : n - 1;
    double drain, buf, ratio, gop, mean_w, target, level, f, l;
    int qp;

    ff_envideo_rc_params(cfg, &drain, &buf);
    /*
     * A new buffer size (the client changed the bitrate, and the buffer with it): keep the
     * fullness as a share of the buffer (run s30: kept in bits, a 4 -> 2 Mbit/s change read
     * as a full buffer and the next second came out at 1.4 Mbit/s)
     */
    if (rc->buf > 0 && buf != rc->buf)
        rc->fill *= buf / rc->buf;
    rc->buf = buf;
    ratio  = av_clipd(rc->c[0] / rc->c[1], 1.0, 20.0);
    gop    = cfg->gop_size > 0 ? cfg->gop_size : 1e6;
    mean_w = (ratio + (gop - 1)) / gop;
    target = drain * (t ? 1.0 : ratio) / mean_w;

    level  = rc->fill + rc->pending;
    f      = 1.0 + (cfg->mode == FF_ENVIDEO_RC_VBR ? 0.5 : 1.0) * (0.5 * buf - level) / buf;
    target *= av_clipd(f, 0.3, 2.0);
    target = FFMIN(target, 0.9 * buf - level + drain);
    target = FFMAX(target, 0.1 * drain);

    l = 6 * log2(rc->c[t] / target);   /* the log step that meets the target */
    /*
     * At most 3 (log steps: H.264 QPs) below the last picture of the type: bits do not follow
     * 1/qstep over a wide range (run rctrace-base, noisy texture: P at QP 31 took 24 kbit, the
     * next one at QP 20 2.26 Mbit, 25x the estimate), so the estimate is only trusted near the
     * step it was measured at. Upward the same limit holds unless the buffer is filling up:
     * then the step rises as far as the buffer needs.
     */
    if (rc->qp[t] >= 0) {
        l = FFMAX(l, rc_logstep(cfg, rc->qp[t]) - 3);
        if (level < 0.8 * buf)
            l = FFMIN(l, rc_logstep(cfg, rc->qp[t]) + 3);
    }
    /*
     * I pictures at most 4 below the P pictures' step (run s23: free I QP went down to 11 and
     * overflowed the buffer at every GOP start)
     */
    if (!t && rc->qp[1] >= 0)
        l = FFMAX(l, rc_logstep(cfg, rc->qp[1]) - 4);
    qp = rc_q_nearest(cfg, l, qmin, qmax);

    rc->qp[t]    = qp;
    *expected    = rc->c[t] / rc_qstep(cfg, qp);
    rc->pending += *expected;
    return qp;
}

int ff_envideo_rc_done(FFEnvideoRC *rc, const FFEnvideoRCConfig *cfg, int is_p, int qp,
                       double expected, double bits)
{
    int t = !!is_p, filler = 0;
    double drain, buf, c = bits * rc_qstep(cfg, qp);

    ff_envideo_rc_params(cfg, &drain, &buf);
    rc->pending = FFMAX(0, rc->pending - expected);
    rc->c[t]    = rc->seen[t] ? 0.5 * rc->c[t] + 0.5 * c : c;
    rc->seen[t] = 1;
    /*
     * Until a P picture is measured, its complexity follows from the I picture's rather than
     * the 1-per-pixel guess: with it too low, the first P pictures came out at QP 23-35 and
     * several times their budget while the QP climbed 3 per picture (replay of a 360p VBR
     * run: I/P complexity about 1.3). Halving rounds the guess toward too high, which the
     * first P picture corrects by falling at most 3 QP.
     */
    if (!t && !rc->seen[1])
        rc->c[1] = rc->c[0] / 1.5;

    rc->fill += bits - drain;
    if (rc->fill < 0) {
        if (cfg->mode == FF_ENVIDEO_RC_CBR_FD && -rc->fill >= 6 * 8) {
            filler = (int)ceil(-rc->fill / 8);
            rc->fill += filler * 8.0;
        }
        rc->fill = FFMAX(rc->fill, 0);
    }
    return filler;
}
