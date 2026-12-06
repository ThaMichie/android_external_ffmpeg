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

/**
 * @file
 * Driver rate control of the envideo (NVENC) encoders: picks each picture's QP from a
 * per-type complexity estimate and a leaky-bucket buffer model, and learns from the bits
 * each picture took. No codec or AVCodecContext state, so tests can replay it.
 */

#ifndef AVCODEC_ENVIDEO_RC_H
#define AVCODEC_ENVIDEO_RC_H

#include <stdint.h>

enum {
    FF_ENVIDEO_RC_CQP,
    FF_ENVIDEO_RC_VBR,
    FF_ENVIDEO_RC_CBR,
    FF_ENVIDEO_RC_CBR_FD,   ///< CBR with filler data on underflow
};

/** The caller's settings, read again for every picture (they may change while encoding). */
typedef struct FFEnvideoRCConfig {
    int     mode;           ///< FF_ENVIDEO_RC_*
    double  bitrate;        ///< bits per second, > 0
    double  fps;            ///< pictures per second, > 0
    double  buffer_size;    ///< the client's buffer in bits, 0 for 1 s of the bitrate
    double  initial_occupancy; ///< the client's initial decoder buffer occupancy, 0 if unset
    int64_t gop_size;       ///< pictures per GOP, <= 0 for one I picture only
    int     qmin, qmax;     ///< in the codec's quantiser units, <= 0 for the defaults
    /**
     * The codec's quantiser step per quantiser index (e.g. VP8's AC quantiser table), q_count
     * entries, increasing. NULL for H.264's QP 0-51 (step 2^((QP-4)/6)).
     */
    const double *qstep_tab;
    int     q_count;
} FFEnvideoRCConfig;

typedef struct FFEnvideoRC {
    double c[2];            ///< complexity of I and P pictures (bits x qstep)
    int    seen[2];
    int    qp[2];           ///< last QP per type, -1 before the first
    double fill;            ///< buffer fullness, bits
    double pending;         ///< expected bits of pictures not done yet
    double buf;             ///< buffer size the fullness refers to
} FFEnvideoRC;

/** The buffer the rate control models and the bits it drains per picture. */
void ff_envideo_rc_params(const FFEnvideoRCConfig *cfg, double *drain, double *buf);

/** Start state for a picture of the given size in pixels. */
void ff_envideo_rc_init(FFEnvideoRC *rc, const FFEnvideoRCConfig *cfg, int pixels);

/**
 * QP of the next picture (is_p: 0 for an I picture, 1 for a P picture). Stores the bits it
 * expects in *expected; pass them back to ff_envideo_rc_done().
 */
int ff_envideo_rc_choose_qp(FFEnvideoRC *rc, const FFEnvideoRCConfig *cfg, int is_p,
                            double *expected);

/**
 * A picture is done: learn its complexity and run the buffer.
 * @return filler bytes to append (CBR_FD on underflow), 0 otherwise
 */
int ff_envideo_rc_done(FFEnvideoRC *rc, const FFEnvideoRCConfig *cfg, int is_p, int qp,
                       double expected, double bits);

#endif /* AVCODEC_ENVIDEO_RC_H */
