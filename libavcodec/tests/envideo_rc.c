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

/*
 * Replays the envideo rate control against a picture-size model shaped like the NVENC
 * measurements on a Pixel C: bits = k / qstep(qp)^alpha with alpha below 1 (bits fall more
 * slowly with QP than 1/qstep on detailed content), an I/P complexity ratio of about 1.3 and
 * +-10 % picture-to-picture noise. Checks every sliding 1 s window and the mean bitrate.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "libavcodec/envideo_rc.c"

static unsigned lcg(unsigned *s)
{
    *s = *s * 1664525u + 1013904223u;
    return *s >> 8;
}

/* VP8's AC quantiser step per index (RFC 6386, ac_qlookup) */
static const double vp8_qstep[128] = {
      4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,  15,  16,  17,  18,  19,
     20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  32,  33,  34,  35,
     36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,
     52,  53,  54,  55,  56,  57,  58,  60,  62,  64,  66,  68,  70,  72,  74,  76,
     78,  80,  82,  84,  86,  88,  90,  92,  94,  96,  98, 100, 102, 104, 106, 108,
    110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140, 143, 146, 149, 152,
    155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205, 209,
    213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
};

typedef struct Case {
    const char *name;
    FFEnvideoRCConfig cfg;
    int    pixels, pictures;
    double alpha;
    int    eq_qp;            ///< quantiser at which a P picture takes its share of the bitrate
    int    change_at;        ///< picture at which the bitrate changes, 0 for none
    double new_bitrate;
    double max_first, max_window, mean_tol;  ///< limits, as multiples of the bitrate
} Case;

static int run(const Case *tc)
{
    FFEnvideoRC rc;
    FFEnvideoRCConfig cfg = tc->cfg;
    double bits[1000], rate[1000], first = 0, worst = 0, total = 0, rate_total = 0;
    int n = (int)lrint(cfg.fps), from = 0, i, ok;
    unsigned seed = 12345;

    ff_envideo_rc_init(&rc, &cfg, tc->pixels);
    for (i = 0; i < tc->pictures; i++) {
        int is_p = cfg.gop_size > 0 ? i % cfg.gop_size != 0 : i != 0;
        double expected, k, noise;
        int qp;

        if (tc->change_at && i == tc->change_at) {
            cfg.bitrate = tc->new_bitrate;
            from = i;
        }
        qp    = ff_envideo_rc_choose_qp(&rc, &cfg, is_p, &expected);
        noise = 0.9 + 0.2 * (lcg(&seed) % 1000) / 1000.0;
        k     = tc->cfg.bitrate / tc->cfg.fps * pow(rc_qstep(&tc->cfg, tc->eq_qp), tc->alpha) *
                (is_p ? 1.0 : 1.3) * noise;
        bits[i] = k / pow(rc_qstep(&cfg, qp), tc->alpha);
        rate[i] = cfg.bitrate;
        ff_envideo_rc_done(&rc, &cfg, is_p, qp, expected, bits[i]);
    }
    for (i = 0; i + n <= tc->pictures; i++) {
        double sum = 0;
        int j;
        if (i < from && i + n > from)
            continue;                       /* windows across the bitrate change */
        for (j = i; j < i + n; j++)
            sum += bits[j];
        sum /= rate[i];
        if (i == 0)
            first = sum;
        if (i >= from)
            worst = FFMAX(worst, sum);
    }
    for (i = from; i < tc->pictures; i++) {
        total      += bits[i];
        rate_total += rate[i] / cfg.fps;
    }
    if (getenv("RC_VERBOSE")) {
        for (i = 0; i + n <= tc->pictures; i += n) {
            double s = 0;
            int j;
            for (j = i; j < i + n; j++)
                s += bits[j];
            printf("  %s second %d: %.3fx of %.0f bit/s\n", tc->name, i / n, s / rate[i], rate[i]);
        }
    }
    ok = first <= tc->max_first && worst <= tc->max_window &&
         fabs(total / rate_total - 1.0) <= tc->mean_tol;
    printf("%-32s first 1 s %.3fx  worst 1 s %.3fx  mean %.3fx  %s\n", tc->name, first,
           worst, total / rate_total, ok ? "ok" : "FAIL");
    return !ok;
}

int main(void)
{
    /*
     * eq_qp: the P-picture QP the recorded runs settled at (360p VBR, 1080p CBR); for the
     * bitrate change one low enough that half the bitrate stays reachable below QP 51
     */
    static const Case cases[] = {
        { "360p30 VBR 1 Mbit/s, I every 1 s",
          { FF_ENVIDEO_RC_VBR, 1e6, 30, 1e6, 0, 30, 0, 0, NULL, 0 }, 640 * 368, 300, 0.59,
          40, 0, 0, 1.25, 10.0, 0.05 },
        { "1080p30 CBR 8 Mbit/s, I every 1 s",
          { FF_ENVIDEO_RC_CBR, 8e6, 30, 8e6, 0, 30, 0, 0, NULL, 0 }, 1920 * 1088, 300, 0.44,
          45, 0, 0, 1.15, 1.15, 0.05 },
        { "720p30 CBR 4 -> 2 Mbit/s at 5 s",
          { FF_ENVIDEO_RC_CBR, 4e6, 30, 4e6, 0, 30, 0, 0, NULL, 0 }, 1280 * 720, 300, 0.5,
          30, 150, 2e6, 1.15, 1.15, 0.05 },
        { "360p30 VP8 VBR 1 Mbit/s, key every 1 s",
          { FF_ENVIDEO_RC_VBR, 1e6, 30, 1e6, 0, 30, 0, 0, vp8_qstep, 128 }, 640 * 368, 300, 0.59,
          60, 0, 0, 1.25, 10.0, 0.05 },
    };
    int i, fail = 0;

    for (i = 0; i < (int)FF_ARRAY_ELEMS(cases); i++)
        fail |= run(&cases[i]);
    return fail;
}
