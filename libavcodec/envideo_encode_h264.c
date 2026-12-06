/*
 * H.264 encoding on NVENC through envideo (Tegra X1 / NVENC interface 5.0)
 *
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
 * The engine codes the slices (slice headers included) from the picture set-up; this file
 * fills the H.264 set-up and writes SPS/PPS with CBS, envideo_encode.c does the rest.
 *
 * Output: control params sub-frame mode 1 (SLICE_FLUSH). With this firmware an H.264 picture
 * completes only in a sub-frame mode that flushes the bitstream writer; in frame mode the
 * last 128-byte block is never written and the job never ends.
 */

#include <envideo/classes/nvenc_drv.h>

#include <math.h>

#include "libavutil/avassert.h"
#include "libavutil/opt.h"

#include "cbs.h"
#include "cbs_h264.h"
#include "codec_internal.h"
#include "envideo_encode.h"
#include "h264.h"
#include "hw_base_encode_h264.h"
#include "hwconfig.h"

#define NVENC_APP_ID_H264               1
#define NVENC_CTRL_CODEC_H264           3

/* control blocks after the 512-byte picture set-up */
#define SETUP_OFF_SLICE  512
#define SETUP_OFF_ME     (SETUP_OFF_SLICE + 128)
#define SETUP_OFF_MD     (SETUP_OFF_ME + 192)
#define SETUP_OFF_Q      (SETUP_OFF_MD + 128)

typedef struct EnvideoEncodeH264Picture {
    int frame_num;
    int idr_pic_id;
    int qp;                          /* chosen by the rate control */
    double rc_bits;                  /* bits the rate control expects for it */
} EnvideoEncodeH264Picture;

enum { RC_CQP, RC_VBR, RC_CBR, RC_CBR_FD };

typedef struct EnvideoEncodeH264Context {
    FFEnvideoEncodeContext common;   /* must be first */

    /* options */
    int qp;
    /*
     * Firmware rate control, an option for measuring the engine's own rate control:
     * mode 1-3 (0 = constant QP), per-row QP, the unit of R/Ravg (0 = bits per
     * pixel, 1 = bits per macroblock, per picture), the expected bits per pixel at QP scale 1
     * that seeds the complexity estimates, and the I/P size ratio.
     */
    int fw_rc, fw_rc_rows, fw_rc_unit, isize_ratio;
    double init_bpp;
    int rc;                          /* -1 auto, else RC_* */
    int me_speed;                    /* measurement: lighter motion search, 0 (full) .. 4 */

    /*
     * Driver rate control, in place of the firmware's own: the
     * firmware codes each picture at a constant QP chosen here from a leaky-bucket buffer
     * model and a per-type complexity estimate (bits x quantiser step).
     */
    int rc_mode;
    double rc_c[2];                  /* complexity of I and P pictures */
    int rc_seen[2];
    int rc_qp[2];                    /* last QP per type */
    double rc_fill;                  /* buffer fullness, bits */
    double rc_pending;               /* expected bits of pictures on the engine */
    double rc_buf;                   /* buffer size the fullness refers to */

    FFHWBaseEncodeH264 units;
    CodedBitstreamContext *cbc;
    CodedBitstreamFragment au;

    int mb_width, mb_height;
    int frame_num, idr_pic_id;
} EnvideoEncodeH264Context;

/* SPS/PPS as CBS writes them; the set-up's sps_data/pps_data are derived from these */
static int envideo_encode_h264_write_headers(AVCodecContext *avctx, uint8_t *data, size_t *len)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    CodedBitstreamFragment *au = &ctx->au;
    int err;

    err = ff_cbs_insert_unit_content(au, -1, H264_NAL_SPS, &ctx->units.raw_sps, NULL);
    if (err >= 0)
        err = ff_cbs_insert_unit_content(au, -1, H264_NAL_PPS, &ctx->units.raw_pps, NULL);
    if (err >= 0)
        err = ff_cbs_write_fragment_data(ctx->cbc, au);
    if (err >= 0 && au->data_size > *len)
        err = AVERROR(ENOSPC);
    if (err >= 0) {
        memcpy(data, au->data, au->data_size);
        *len = au->data_size;
    }
    ff_cbs_fragment_reset(au);
    return err;
}

/*
 * Firmware picture-level rate control (modes 1-3), field meanings from NVIDIA's public
 * nvenc_drv.h; the units of R/Ravg are what rcsweep measures (fw_rc_unit).
 */
static void envideo_encode_h264_fill_rc(AVCodecContext *avctx, nvenc_h264_rc_s *rc)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    double fps   = avctx->framerate.num > 0 ? av_q2d(avctx->framerate) : 30.0;
    double units = ctx->fw_rc_unit ? (double)ctx->mb_width * ctx->mb_height
                                   : (double)avctx->width * avctx->height;
    int64_t rate = avctx->bit_rate > 0 ? avctx->bit_rate : 2000000;
    int64_t peak = avctx->rc_max_rate > rate ? avctx->rc_max_rate : rate;
    int64_t buf  = avctx->rc_buffer_size > 0 ? avctx->rc_buffer_size : rate;
    int qmin = avctx->qmin > 0 ? avctx->qmin : 1, qmax = avctx->qmax > 0 && avctx->qmax <= 51 ? avctx->qmax : 51;

    rc->hrd_type = 1;                                 /* VCL */
    for (int t = 0; t < 3; t++) {
        rc->minQP[t] = qmin;
        rc->maxQP[t] = qmax;
        rc->rhopbi[t] = 1u << 8;                      /* 1.0, 23.8 */
    }
    rc->maxQPD = 51;
    rc->baseQPD = 0;
    rc->framerate = (uint32_t)lrint(fps);
    rc->buffersize = rc->nal_cpb_size = rc->vcl_cpb_size = (uint32_t)FFMIN(buf, UINT32_MAX);
    rc->nal_bitrate = rc->vcl_bitrate = (uint32_t)FFMIN(peak, UINT32_MAX);
    rc->gop_length = avctx->gop_size > 0 ? avctx->gop_size : 0xffffffff;
    rc->Np = (uint32_t)FFMIN(avctx->gop_size > 0 ? avctx->gop_size : 1 << 20, 1 << 20) << 4;   /* 27.4 */
    rc->Ravg = (uint32_t)lrint(rate * 256.0 / (fps * units));
    rc->R    = (uint32_t)lrint(peak * 256.0 / (fps * units));
    rc->ab_alpha = ctx->qp;
    rc->iSizeRatioX = ctx->isize_ratio;
    rc->iSizeRatioY = 1;
}

/*
 * Motion search for a P picture: temporal, spatial and constant (0,0) hints on stamps 1,
 * 3 and 4, each searched; six stamp shapes; vectors within +-128 pixels; quarter-pel
 * refinement of the search candidates; MV cost in both pipes; a 110-macroblock search
 * cache. With an all-zero block the engine codes every macroblock intra.
 */
static void envideo_encode_h264_fill_me(nvenc_h264_me_control_s *me, int speed)
{
    static const struct { uint32_t m0, m1; uint8_t h, v; } shapes[6] = {
        { 0x1C080000, 0x00000008, 0, 1 }, { 0x1C080000, 0x00000008, 0, 1 },
        { 0x0C0C0000, 0x00000000, 0, 1 }, { 0x1C080000, 0x00000008, 1, 1 },
        { 0x1C0C0881, 0x81080818, 0, 1 }, { 0x0C0C0000, 0x00000000, 1, 1 },
    };
    nvenc_h264_me_stamp_s *sh[6] = { &me->shape0, &me->shape1, &me->shape2,
                                     &me->shape3, &me->shape4, &me->shape5 };

    if (speed < 3) {                 /* me_speed 3+: no temporal hints */
        me->predsrc.self_temporal_enable  = me->predsrc.self_temporal_search = 1;
        me->predsrc.self_temporal_stamp_l0 = me->predsrc.self_temporal_stamp_l1 = 1;
    }
    me->predsrc.self_spatial_enable   = me->predsrc.self_spatial_search  = 1;
    me->predsrc.self_spatial_stamp_l0 = me->predsrc.self_spatial_stamp_l1 = 3;
    me->predsrc.const_mv_enable       = me->predsrc.const_mv_search      = 1;
    me->predsrc.const_mv_stamp_l0     = me->predsrc.const_mv_stamp_l1    = 4;
    for (int i = 0; i < 6; i++) {
        sh[i]->bitmask[0] = shapes[i].m0;
        sh[i]->bitmask[1] = shapes[i].m1;
        sh[i]->hor_adjust = shapes[i].h;
        sh[i]->ver_adjust = shapes[i].v;
    }
    me->limit_mv.mv_limit_enable = 1;
    me->limit_mv.left_mvx_int = -128;
    me->limit_mv.right_mvx_int = 127;
    me->limit_mv.top_mvy_int  = -128;
    me->limit_mv.bottom_mvy_int = 127;
    me->refinement_mode         = speed < 2;      /* me_speed 2+: half-pel refinement */
    me->refine_on_search_enable = speed < 1;      /* me_speed 1+: no refinement on search */
    me->fps_mvcost = me->sps_mvcost = me->sps_cost_func = 1;
    me->mbc_mb_size = speed < 4 ? 110 : 54;       /* me_speed 4: half the search cache */
}

static double rc_qstep(int qp)
{
    return pow(2.0, (qp - 4) / 6.0);
}

static void rc_params(AVCodecContext *avctx, double *drain, double *buf)
{
    double fps  = avctx->framerate.num > 0 ? av_q2d(avctx->framerate) : 30.0;
    double rate = avctx->bit_rate > 0 ? avctx->bit_rate : 2000000;
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    *drain = rate / fps;
    *buf   = avctx->rc_buffer_size > 0 ? avctx->rc_buffer_size : rate;   /* default 1 s */
    /*
     * Constant bitrate: no 1 s window may carry more than 15 % over the target (CDD 5.2; CTS
     * VideoEncoderTargetBitrateTest checks every sliding 1 s window). A window can exceed the
     * target by as much as the buffer fills up in it (at most 90 % of the buffer here), so
     * model a buffer of 0.16 s of the bitrate, whatever larger one the caller allows.
     */
    if (ctx->rc_mode == RC_CBR || ctx->rc_mode == RC_CBR_FD)
        *buf = FFMIN(*buf, 0.16 * rate);
}

/*
 * QP of the next picture. Budget: the GOP's bits spread over its pictures, I pictures weighted
 * by the measured I/P complexity ratio; scaled toward a half-full buffer (gently for VBR) and
 * capped so the buffer stays below 90 %. Read at issue time: bitrate and frame rate changes
 * apply from the next picture.
 */
static int envideo_encode_h264_choose_qp(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    EnvideoEncodeH264Picture *hp  = ff_envideo_encode_codec_priv(pic);
    int t = pic->type == FF_HW_PICTURE_TYPE_P;
    int qmin = avctx->qmin > 0 ? avctx->qmin : 10, qmax = avctx->qmax > 0 && avctx->qmax <= 51 ? avctx->qmax : 51;
    double drain, buf, ratio, gop, mean_w, target, level, f;
    int qp;

    if (ctx->rc_mode == RC_CQP) {
        hp->qp = ctx->qp;
        return hp->qp;
    }
    rc_params(avctx, &drain, &buf);
    /*
     * A new buffer size (the client changed the bitrate, and the buffer with it): keep the
     * fullness as a share of the buffer (run s30: kept in bits, a 4 -> 2 Mbit/s change read
     * as a full buffer and the next second came out at 1.4 Mbit/s)
     */
    if (ctx->rc_buf > 0 && buf != ctx->rc_buf) {
        ctx->rc_fill *= buf / ctx->rc_buf;
    }
    ctx->rc_buf = buf;
    ratio  = av_clipd(ctx->rc_c[0] / ctx->rc_c[1], 1.0, 20.0);
    gop    = avctx->gop_size > 0 ? avctx->gop_size : 1e6;
    mean_w = (ratio + (gop - 1)) / gop;
    target = drain * (t ? 1.0 : ratio) / mean_w;

    level  = ctx->rc_fill + ctx->rc_pending;
    f      = 1.0 + (ctx->rc_mode == RC_VBR ? 0.5 : 1.0) * (0.5 * buf - level) / buf;
    target *= av_clipd(f, 0.3, 2.0);
    target = FFMIN(target, 0.9 * buf - level + drain);
    target = FFMAX(target, 0.1 * drain);

    qp = lrint(4 + 6 * log2(ctx->rc_c[t] / target));
    /*
     * At most 3 below the last picture of the type: bits do not follow 1/qstep over a wide
     * QP range (run rctrace-base, noisy texture: P at QP 31 took 24 kbit, the next one at
     * QP 20 2.26 Mbit, 25x the estimate), so the estimate is only trusted near the QP it
     * was measured at. Upward the same limit holds unless the buffer is filling up: then
     * the QP rises as far as the buffer needs.
     */
    if (ctx->rc_qp[t] >= 0) {
        qp = FFMAX(qp, ctx->rc_qp[t] - 3);
        if (level < 0.8 * buf)
            qp = FFMIN(qp, ctx->rc_qp[t] + 3);
    }
    /*
     * I pictures at most 4 below the P pictures' QP (run s23: free I QP went down to 11 and
     * overflowed the buffer at every GOP start)
     */
    if (!t && ctx->rc_qp[1] >= 0)
        qp = FFMAX(qp, ctx->rc_qp[1] - 4);
    qp = av_clip(qp, qmin, qmax);

    ctx->rc_qp[t] = qp;
    hp->qp        = qp;
    hp->rc_bits   = ctx->rc_c[t] / rc_qstep(qp);
    ctx->rc_pending += hp->rc_bits;
    return qp;
}

/* a picture is done: learn its complexity, run the buffer, and pad (CBR_FD) on underflow */
static int envideo_encode_h264_picture_done(AVCodecContext *avctx, FFHWBaseEncodePicture *pic,
                                           const nvenc_pic_stat_s *stat)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    EnvideoEncodeH264Picture *hp  = ff_envideo_encode_codec_priv(pic);
    int t = pic->type == FF_HW_PICTURE_TYPE_P;
    double drain, buf, bits = stat->total_bit_count, c = bits * rc_qstep(hp->qp);
    int filler = 0;

    if (ctx->rc_mode == RC_CQP)
        return 0;
    rc_params(avctx, &drain, &buf);
    ctx->rc_pending = FFMAX(0, ctx->rc_pending - hp->rc_bits);
    ctx->rc_c[t]    = ctx->rc_seen[t] ? 0.5 * ctx->rc_c[t] + 0.5 * c : c;
    ctx->rc_seen[t] = 1;
    /*
     * Until a P picture is measured, its complexity follows from the I picture's rather than
     * the 1-per-pixel guess: with it too low, the first P pictures came out at QP 23-35 and
     * several times their budget while the QP climbed 3 per picture (replay of a 360p VBR
     * run: I/P complexity about 1.3). Halving rounds the guess toward too high, which the
     * first P picture corrects by falling at most 3 QP.
     */
    if (!t && !ctx->rc_seen[1])
        ctx->rc_c[1] = ctx->rc_c[0] / 1.5;

    ctx->rc_fill += bits - drain;
    if (ctx->rc_fill < 0) {
        if (ctx->rc_mode == RC_CBR_FD && -ctx->rc_fill >= 6 * 8) {
            filler = (int)ceil(-ctx->rc_fill / 8);
            ctx->rc_fill += filler * 8.0;
        }
        ctx->rc_fill = FFMAX(ctx->rc_fill, 0);
    }
    if (ctx->rc_fill > buf)
        av_log(avctx, AV_LOG_WARNING, "Picture %"PRId64": buffer overflow (%.0f of %.0f bits).\n",
               pic->encode_order, ctx->rc_fill, buf);
    av_log(avctx, AV_LOG_DEBUG, "rc: pic %"PRId64" qp %d bits %.0f expected %.0f fill %.0f filler %d\n",
           pic->encode_order, hp->qp, bits, hp->rc_bits, ctx->rc_fill, filler);
    return filler;
}

/* filler data NAL unit (type 12) of n bytes, 4-byte start code */
static void envideo_encode_h264_write_filler(uint8_t *dst, size_t n)
{
    av_assert0(n >= 6);
    memcpy(dst, "\0\0\0\1\x0c", 5);
    memset(dst + 5, 0xff, n - 6);
    dst[n - 1] = 0x80;
}

/*
 * frame_num and idr_pic_id, at issue time: hw_base_encode decides a picture's type after
 * creating it, so numbering at creation saw every picture as an IDR and wrote frame_num 0 into
 * every P slice (run s34). Pictures are issued in coding order.
 */
static void envideo_encode_h264_number_picture(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    EnvideoEncodeH264Picture *hp  = ff_envideo_encode_codec_priv(pic);

    if (pic->type == FF_HW_PICTURE_TYPE_IDR) {
        ctx->frame_num = 0;
        hp->idr_pic_id = ctx->idr_pic_id++ & 0xffff;
    }
    hp->frame_num = ctx->frame_num;
    if (pic->is_reference)
        ctx->frame_num = (ctx->frame_num + 1) &
                         ((1 << (ctx->units.raw_sps.log2_max_frame_num_minus4 + 4)) - 1);
}

static void envideo_encode_h264_fill_setup(AVCodecContext *avctx, FFHWBaseEncodePicture *pic,
                                           uint8_t *base, const AVEnvideoFrame *in, int in_pitch)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    FFEnvideoEncodeContext   *com = &ctx->common;
    EnvideoEncodeH264Picture *hp  = ff_envideo_encode_codec_priv(pic);
    const H264RawSPS *sps = &ctx->units.raw_sps;
    const H264RawPPS *pps = &ctx->units.raw_pps;
    nvenc_h264_drv_pic_setup_s *s  = (void *)base;
    nvenc_h264_slice_control_s *sl = (void *)(base + SETUP_OFF_SLICE);
    nvenc_h264_me_control_s    *me = (void *)(base + SETUP_OFF_ME);
    nvenc_h264_md_control_s    *md = (void *)(base + SETUP_OFF_MD);
    nvenc_h264_pic_control_s   *pc = &s->pic_control;
    int is_p = pic->type == FF_HW_PICTURE_TYPE_P;
    int qp;

    envideo_encode_h264_number_picture(avctx, pic);
    qp = envideo_encode_h264_choose_qp(avctx, pic);

    memset(base, 0, FF_ENVIDEO_ENC_SETUP_SIZE);
    s->magic = NVENC_MAGIC_5_0;

    /* input: NV12 as the envideo frame lays it out (block-linear, or pitch-linear) */
    s->input_cfg.frame_width_minus1  = com->coded_width  - 1;   /* SPS crops to avctx size */
    s->input_cfg.frame_height_minus1 = com->coded_height - 1;
    s->input_cfg.sfc_pitch           = in_pitch;
    s->input_cfg.sfc_pitch_chroma    = in_pitch;
    s->input_cfg.tiled_16x16         = 0;
    s->input_cfg.block_height        = in->is_pitch ? 0 : ff_ctz(in->gob_height);
    s->input_cfg.memory_mode         = 0;   /* semi-planar */

    /* reconstruction and references: 16x16-tiled, luma then chroma in one buffer */
    s->refpic_cfg = s->input_cfg;
    s->refpic_cfg.sfc_pitch = s->refpic_cfg.sfc_pitch_chroma = com->recon_pitch;
    s->refpic_cfg.tiled_16x16 = 1;
    s->refpic_cfg.block_height = 0;
    s->refpic_cfg.chroma_top_frm_offset = com->recon_luma_size / 256;
    s->outputpic_cfg = s->refpic_cfg;

    s->sps_data.profile_idc       = sps->profile_idc;
    s->sps_data.level_idc         = sps->level_idc;
    s->sps_data.chroma_format_idc = sps->chroma_format_idc;
    s->sps_data.pic_order_cnt_type = sps->pic_order_cnt_type;
    s->sps_data.log2_max_frame_num_minus4 = sps->log2_max_frame_num_minus4;
    s->sps_data.log2_max_pic_order_cnt_lsb_minus4 = sps->log2_max_pic_order_cnt_lsb_minus4;
    s->sps_data.frame_mbs_only    = sps->frame_mbs_only_flag;

    s->pps_data.pic_param_set_id  = pps->pic_parameter_set_id;
    s->pps_data.entropy_coding_mode_flag = pps->entropy_coding_mode_flag;
    s->pps_data.num_ref_idx_l0_active_minus1 = pps->num_ref_idx_l0_default_active_minus1;
    s->pps_data.pic_init_qp_minus26 = pps->pic_init_qp_minus26;
    s->pps_data.chroma_qp_index_offset = pps->chroma_qp_index_offset;
    s->pps_data.second_chroma_qp_index_offset = pps->second_chroma_qp_index_offset;
    s->pps_data.constrained_intra_pred_flag = pps->constrained_intra_pred_flag;
    s->pps_data.deblocking_filter_control_present_flag = pps->deblocking_filter_control_present_flag;
    s->pps_data.transform_8x8_mode_flag = pps->transform_8x8_mode_flag;
    s->pps_data.pic_order_present_flag = pps->bottom_field_pic_order_in_frame_present_flag;

    s->rate_control.QP[0] = s->rate_control.QP[1] = s->rate_control.QP[2] = qp;
    s->rate_control.maxQP[0] = s->rate_control.maxQP[1] = s->rate_control.maxQP[2] = 51;
    s->rate_control.gop_length = 0xffffffff;
    if (ctx->fw_rc)
        envideo_encode_h264_fill_rc(avctx, &s->rate_control);

    pc->slice_control_offset = SETUP_OFF_SLICE;
    pc->me_control_offset    = SETUP_OFF_ME;
    pc->md_control_offset    = SETUP_OFF_MD;
    pc->q_control_offset     = SETUP_OFF_Q;
    pc->hist_buf_size        = com->history_size;
    pc->bitstream_buf_size   = com->bitstream_size;
    pc->pic_type             = pic->type == FF_HW_PICTURE_TYPE_IDR ? 3 :
                               pic->type == FF_HW_PICTURE_TYPE_I   ? 2 : 0;
    pc->ref_pic_flag         = pic->is_reference;
    pc->frame_num            = hp->frame_num;
    pc->idr_pic_id           = hp->idr_pic_id;
    pc->slice_mode           = 1;   /* static slices from the control array */
    pc->e4byteStartCode      = 1;
    pc->ipcm_rewind_enable   = 1;
    pc->mpec_threshold       = ctx->mb_width;
    memset(pc->l0, 0xfe, sizeof(pc->l0));   /* unused list entries */
    memset(pc->l1, 0xfe, sizeof(pc->l1));
    if (is_p) {
        pc->l0[0]          = 0;     /* reference slot 0: method 0x400 */
        pc->temp_dist_l0[0] = 1;
    }

    sl->num_mb       = ctx->mb_width * ctx->mb_height;
    sl->qp_avr       = qp;
    sl->qp_slice_max = 51;
    sl->force_intra  = !is_p;

    md->intra_luma4x4_mode_enable   = 0x1ff;
    md->intra_luma16x16_mode_enable = 0xf;
    md->intra_chroma_mode_enable    = 0xf;
    md->ip_search_mode              = pps->transform_8x8_mode_flag ? 0x7 : 0x5;
    md->intra_nxn_bias_multiplier       = 24;
    md->intra_most_prob_bias_multiplier = 4;
    if (is_p) {
        md->l0_part_16x16_enable = md->l0_part_16x8_enable = 1;
        md->l0_part_8x16_enable  = md->l0_part_8x8_enable  = 1;
        md->pskip_enable  = 1;
        md->mv_cost_enable = 1;
        envideo_encode_h264_fill_me(me, ctx->me_speed);
    }
}

static uint32_t envideo_encode_h264_control_params(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    /*
     * FORCE_OUT_PIC: without it the engine completes the picture but never writes the
     * reconstruction, so every later P picture predicts from an empty reference.
     */
    return NVENC_CTRL_CODEC_H264 | NVENC_CTRL_SUBFRAME(1) |
           (pic->type != FF_HW_PICTURE_TYPE_B ? NVENC_CTRL_FORCE_OUT_PIC : 0) |
           NVENC_CTRL_RC_MODE(ctx->fw_rc ? ctx->fw_rc | (ctx->fw_rc_rows ? 0x10 : 0) : 0);
}

static const FFEnvideoEncodeType envideo_encode_type_h264 = {
    .app_id            = NVENC_APP_ID_H264,
    .picture_priv_size = sizeof(EnvideoEncodeH264Picture),
    .fill_setup        = &envideo_encode_h264_fill_setup,
    .control_params    = &envideo_encode_h264_control_params,
    .write_headers     = &envideo_encode_h264_write_headers,
    .picture_done      = &envideo_encode_h264_picture_done,
    .write_filler      = &envideo_encode_h264_write_filler,
};

static int envideo_encode_h264_init_params(AVCodecContext *avctx)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    FFHWBaseEncodeH264Opts opts = { 0 };
    H264RawSPS *sps = &ctx->units.raw_sps;
    H264RawPPS *pps = &ctx->units.raw_pps;
    int err;

    opts.mb_width     = ctx->mb_width;
    opts.mb_height    = ctx->mb_height;
    opts.cabac        = 0;            /* CAVLC until CABAC is measured on this firmware */
    opts.fixed_qp_idr = ctx->qp;
    opts.bit_rate     = avctx->bit_rate;

    err = ff_hw_base_encode_init_params_h264(&ctx->common.base, avctx, &ctx->units, &opts);
    if (err < 0)
        return err;

    /*
     * What the engine's slice headers assume (runs s5-s10): Constrained Baseline, frame
     * pictures, POC type 2 (no B-frames), one reference, CAVLC, no 8x8 transform.
     */
    sps->profile_idc             = AV_PROFILE_H264_BASELINE;
    sps->constraint_set1_flag    = 1;
    sps->pic_order_cnt_type      = 2;
    sps->max_num_ref_frames      = 1;
    sps->frame_mbs_only_flag     = 1;
    pps->entropy_coding_mode_flag = 0;
    pps->transform_8x8_mode_flag  = 0;
    pps->num_ref_idx_l0_default_active_minus1 = 0;
    pps->num_ref_idx_l1_default_active_minus1 = 0;
    pps->pic_init_qp_minus26     = ctx->qp - 26;
    pps->deblocking_filter_control_present_flag = 1;
    return 0;
}

static av_cold int envideo_encode_h264_close(AVCodecContext *avctx)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    ff_envideo_encode_close(avctx);
    ff_cbs_fragment_free(&ctx->au);
    ff_cbs_close(&ctx->cbc);
    return 0;
}

static av_cold int envideo_encode_h264_init(AVCodecContext *avctx)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    int err;

    /*
     * The engine codes whole macroblocks: other sizes are coded at the next multiple of 16
     * and cropped in the SPS (1080 lines as 1088). Envideo surfaces are allocated with
     * 32-line alignment, so the engine's reads of the padding rows stay inside the frame.
     * 4:2:0 cropping works in pairs of pixels.
     */
    if (avctx->width % 2 || avctx->height % 2) {
        av_log(avctx, AV_LOG_ERROR, "Width and height must be even.\n");
        return AVERROR(EINVAL);
    }
    ctx->mb_width  = (avctx->width  + 15) / 16;
    ctx->mb_height = (avctx->height + 15) / 16;

    err = ff_envideo_encode_init(avctx, &envideo_encode_type_h264,
                                 16 * ctx->mb_width, 16 * ctx->mb_height,
                                 ctx->mb_width, ctx->mb_height);
    if (err < 0)
        return err;

    /*
     * Persistent RC state (method 0x724), as NVIDIA's public header says to start a stream:
     * zero, VBR fullness 0, complexities 16 x the expected bits per pixel at QP scale 1.
     */
    if (ctx->fw_rc) {
        nvenc_persistent_state_s *ps = envideo_map_get_cpu_addr(ctx->common.rc_process);
        int32_t w = (int32_t)(ctx->init_bpp * 16);
        memset(ps, 0, sizeof(*ps));
        ps->Bavg = 0;
        for (int i = 0; i < 3; i++) {
            ps->Wpbi[i] = w;
            for (int t = 0; t < 3; t++)
                ps->Whist[i][t] = w;
        }
    }

    /*
     * Rate control: the firmware's own (fw_rc, measured to miss its target: run s19), else the
     * driver's for a bitrate (constant bitrate when the peak equals it), else constant QP.
     */
    ctx->rc_mode = ctx->fw_rc ? RC_CQP : ctx->rc >= 0 ? ctx->rc :
                   avctx->bit_rate <= 0 ? RC_CQP :
                   avctx->rc_max_rate > 0 && avctx->rc_max_rate <= avctx->bit_rate ? RC_CBR : RC_VBR;
    if (ctx->rc_mode != RC_CQP && avctx->bit_rate <= 0) {
        av_log(avctx, AV_LOG_ERROR, "Rate control needs a bitrate.\n");
        return AVERROR(EINVAL);
    }
    /*
     * Starting complexities per pixel (bits x qstep), on the high side: too low a guess codes
     * the first pictures at too low a QP and overfills the buffer (run s30, QCIF: 2.8x more
     * than the 320x240-based guess; run rctrace-base, 1080p noisy texture: the first IDR
     * measured 9.0 per pixel against a guess of 4.0 and took 1.84 Mbit for a 0.82 Mbit
     * budget); too high costs one IDR some quality. The first IDR's QP thus follows from the
     * bitrate per pixel: its budget is the buffer's free part plus one picture. They adapt
     * from the first pictures.
     */
    ctx->rc_c[0]  = 10.0 * avctx->width * avctx->height;
    ctx->rc_c[1]  = 1.0 * avctx->width * avctx->height;
    ctx->rc_qp[0] = ctx->rc_qp[1] = -1;
    /*
     * The decoder starts once its buffer is as full as the client says, else 90 % full (the
     * usual HRD initial delay, as x264 and libavcodec's rate control start): the encoder-side
     * buffer holds 10 %, and the first IDR may use the other 80 % plus its own picture's
     * drain. A 1 s window still exceeds the target by at most the 90 % swing of the buffer
     * (0.16 s for CBR: 14.4 %). Run s23 (half of a 1 s buffer spent at once from empty)
     * predates the 0.16 s CBR buffer.
     */
    {
        double drain, buf;
        rc_params(avctx, &drain, &buf);
        /*
         * VBR steers toward a half-full buffer, so it starts there: from 10 % it took the
         * difference as credit and spent it in the first second (replay of a 360p VBR run:
         * first 1 s window 1.35x instead of 1.19x, 10 s mean 1.04x instead of 1.00x).
         */
        ctx->rc_fill = avctx->rc_initial_buffer_occupancy > 0 ?
                       FFMAX(0, buf - avctx->rc_initial_buffer_occupancy) :
                       (ctx->rc_mode == RC_VBR ? 0.5 : 0.1) * buf;
    }

    err = ff_cbs_init(&ctx->cbc, AV_CODEC_ID_H264, avctx);
    if (err < 0)
        return err;
    err = envideo_encode_h264_init_params(avctx);
    if (err < 0)
        return err;
    return ff_envideo_encode_write_extradata(avctx, 256);
}

#define OFFSET(x) offsetof(EnvideoEncodeH264Context, x)
#define FLAGS (AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM)
static const AVOption envideo_encode_h264_options[] = {
    /* hw_base_encode's common options, minus b_depth: this engine has no B-frames */
    { "idr_interval", "Distance (in I-frames) between key frames",
      OFFSET(common.base.idr_interval), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, INT_MAX, FLAGS },
    { "async_depth", "Pictures in flight on the engine",
      OFFSET(common.base.async_depth), AV_OPT_TYPE_INT, { .i64 = 2 }, 1, MAX_ASYNC_DEPTH, FLAGS },
    { "qp", "Constant QP (I and P)", OFFSET(qp), AV_OPT_TYPE_INT, { .i64 = 26 }, 0, 51, FLAGS },
    /* firmware rate control, for measurement only (not a supported mode yet) */
    { "me_speed", "Measurement: lighter motion search for speed, 0 (full) to 4", OFFSET(me_speed), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 4, FLAGS },
    { "rc", "Rate control (default: from the bitrate settings)", OFFSET(rc), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, RC_CBR_FD, FLAGS, .unit = "rc" },
        { "auto",   NULL, 0, AV_OPT_TYPE_CONST, { .i64 = -1 },        0, 0, FLAGS, .unit = "rc" },
        { "cqp",    NULL, 0, AV_OPT_TYPE_CONST, { .i64 = RC_CQP },    0, 0, FLAGS, .unit = "rc" },
        { "vbr",    NULL, 0, AV_OPT_TYPE_CONST, { .i64 = RC_VBR },    0, 0, FLAGS, .unit = "rc" },
        { "cbr",    NULL, 0, AV_OPT_TYPE_CONST, { .i64 = RC_CBR },    0, 0, FLAGS, .unit = "rc" },
        { "cbr_fd", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = RC_CBR_FD }, 0, 0, FLAGS, .unit = "rc" },
    { "fw_rc", "Firmware RC mode (0 constant QP, 1-3 picture-level)", OFFSET(fw_rc), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 3, FLAGS },
    { "fw_rc_rows", "Firmware per-row QP (RC bit 0x10)", OFFSET(fw_rc_rows), AV_OPT_TYPE_BOOL, { .i64 = 0 }, 0, 1, FLAGS },
    { "fw_rc_unit", "Unit of R/Ravg: 0 bits per pixel, 1 bits per macroblock", OFFSET(fw_rc_unit), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 1, FLAGS },
    { "isize_ratio", "Firmware RC I/P picture size ratio", OFFSET(isize_ratio), AV_OPT_TYPE_INT, { .i64 = 3 }, 1, 16, FLAGS },
    { "init_bpp", "Expected bits per pixel at QP scale 1 (seeds the RC state)", OFFSET(init_bpp), AV_OPT_TYPE_DOUBLE, { .dbl = 1.0 }, 0.01, 16, FLAGS },
    { NULL },
};

static const FFCodecDefault envideo_encode_h264_defaults[] = {
    { "b",  "0" },
    { "g",  "30" },
    { "bf", "0" },
    { "qmin", "-1" },   /* unset: the firmware RC gets 1..51 (FFmpeg's default 31 capped it) */
    { "qmax", "-1" },
    { NULL },
};

static const AVClass envideo_encode_h264_class = {
    .class_name = "h264_envideo",
    .item_name  = av_default_item_name,
    .option     = envideo_encode_h264_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

static const AVCodecHWConfigInternal *const envideo_encode_h264_hw_configs[] = {
    HW_CONFIG_ENCODER_FRAMES(ENVIDEO, ENVIDEO),
    NULL,
};

const FFCodec ff_h264_envideo_encoder = {
    .p.name         = "h264_envideo",
    CODEC_LONG_NAME("H.264/AVC (envideo, NVENC)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_H264,
    .priv_data_size = sizeof(EnvideoEncodeH264Context),
    .init           = &envideo_encode_h264_init,
    FF_CODEC_RECEIVE_PACKET_CB(&ff_envideo_encode_receive_packet),
    .close          = &envideo_encode_h264_close,
    .p.priv_class   = &envideo_encode_h264_class,
    .p.capabilities = AV_CODEC_CAP_DELAY | AV_CODEC_CAP_HARDWARE |
                      AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    .caps_internal  = FF_CODEC_CAP_NOT_INIT_THREADSAFE | FF_CODEC_CAP_INIT_CLEANUP,
    .defaults       = envideo_encode_h264_defaults,
    CODEC_PIXFMTS(AV_PIX_FMT_ENVIDEO),
    .hw_configs     = envideo_encode_h264_hw_configs,
    .p.wrapper_name = "envideo",
};
