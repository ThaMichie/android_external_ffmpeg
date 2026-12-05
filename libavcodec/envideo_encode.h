/*
 * Shared code of the envideo (Tegra X1 NVENC) encoders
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

#ifndef AVCODEC_ENVIDEO_ENCODE_H
#define AVCODEC_ENVIDEO_ENCODE_H

#include <stdint.h>
#include <envideo/envideo.h>
#include <envideo/classes/nvenc_drv.h>

#include "libavutil/hwcontext_envideo.h"

#include "avcodec.h"
#include "hw_base_encode.h"

/* Methods of the NVENC class (open-gpu-doc clc5b7.h; the same offsets in clc9b7.h) */
#define NVENC_SET_APPLICATION_ID        0x200
#define NVENC_EXECUTE                   0x300
#define   NVENC_EXECUTE_AWAKEN          (1u << 8)
#define NVENC_SET_IN_REF_PIC_LUMA(i)    (0x400 + 4 * (i))
#define NVENC_SET_CONTROL_PARAMS        0x700
#define   NVENC_CTRL_FORCE_OUT_PIC      (1u << 8)
#define   NVENC_CTRL_SUBFRAME(m)        ((uint32_t)(m) << 17)
#define   NVENC_CTRL_RC_MODE(m)         ((uint32_t)(m) << 24)
#define NVENC_SET_PICTURE_INDEX         0x704
#define NVENC_SET_IN_RCDATA             0x70c
#define NVENC_SET_IN_DRV_PIC_SETUP      0x710
#define NVENC_SET_OUT_ENC_STATUS        0x718
#define NVENC_SET_OUT_BITSTREAM         0x71c
#define NVENC_SET_IOHISTORY             0x720
#define NVENC_SET_IO_RC_PROCESS         0x724
#define NVENC_SET_OUT_COLOC_DATA        0x72c
#define NVENC_SET_OUT_REF_PIC_LUMA      0x730
#define NVENC_SET_IN_CUR_PIC            0x734
#define NVENC_SET_IN_MEPRED             0x738
#define NVENC_SET_OUT_MEPRED            0x73c
#define NVENC_SET_IN_CUR_PIC_CHROMA_U   0x740

/* Interface 5.0: the Tegra X1 firmware rejects other magics (status code 0x20) */
#define NVENC_MAGIC_5_0                 0xd0b70006

/* One job map: the picture set-up and its control blocks, then the command buffer */
#define FF_ENVIDEO_ENC_SETUP_SIZE       4096
#define FF_ENVIDEO_ENC_CMDBUF_SIZE      4096

typedef struct FFEnvideoEncodePicture {
    AVBufferRef  *job_ref;           /* AVEnvideoJob: set-up + command buffer */
    EnvideoMap   *status;
    EnvideoMap   *bitstream;
    EnvideoMap   *recon;             /* reconstructed picture, 16x16-tiled, luma then chroma */
    EnvideoFence  fence;
    /* followed by the codec's own per-picture data (FFEnvideoEncodeType.picture_priv_size) */
} FFEnvideoEncodePicture;

struct FFEnvideoEncodeContext;

typedef struct FFEnvideoEncodeType {
    uint32_t app_id;                 /* method 0x200: 1 H.264, 2 VP8, 3 H.265 */
    size_t   picture_priv_size;
    int      mepred_on_every_picture; /* H.265: always; H.264: P pictures only */

    /* codec part of a picture's set-up (frame_num, POC, ...); may be NULL */
    int (*init_picture)(AVCodecContext *avctx, FFHWBaseEncodePicture *pic);
    /* fill the picture set-up in the job map (FF_ENVIDEO_ENC_SETUP_SIZE bytes) */
    void (*fill_setup)(AVCodecContext *avctx, FFHWBaseEncodePicture *pic, uint8_t *setup,
                       const AVEnvideoFrame *in, int in_pitch);
    /* value of method 0x700 */
    uint32_t (*control_params)(AVCodecContext *avctx, FFHWBaseEncodePicture *pic);
    /* parameter sets, written before IDR pictures and as extradata; NULL if the codec has none */
    int (*write_headers)(AVCodecContext *avctx, uint8_t *data, size_t *len);
    /* codec-specific buffer methods, pushed after the common ones and before EXECUTE; may be NULL */
    int (*push_methods)(AVCodecContext *avctx, FFHWBaseEncodePicture *pic, EnvideoCmdbuf *cb);
    /*
     * build the packet from the status and bitstream buffers once the picture is done; NULL
     * for the common status layout (nvenc_pic_stat_s) and one bitstream buffer
     */
    int (*output)(AVCodecContext *avctx, FFHWBaseEncodePicture *pic, AVPacket *pkt);
    /* release the codec's per-picture data; may be NULL */
    void (*free_picture)(AVCodecContext *avctx, FFHWBaseEncodePicture *pic);
    /*
     * a picture completed with this status (common layout), before its packet is built: the
     * codec's rate control learns from it. Returns how many filler bytes to append to the
     * packet (written by write_filler), or a negative error. May be NULL.
     */
    int (*picture_done)(AVCodecContext *avctx, FFHWBaseEncodePicture *pic,
                        const nvenc_pic_stat_s *stat);
    /* write n (at least 6) bytes of filler data for picture_done */
    void (*write_filler)(uint8_t *dst, size_t n);
} FFEnvideoEncodeType;

typedef struct FFEnvideoEncodeContext {
    FFHWBaseEncodeContext base;      /* must be first */
    FFHWEncodePictureOperation op;
    const FFEnvideoEncodeType *codec;

    EnvideoDevice  *device;
    EnvideoChannel *channel;
    AVEnvideoJobPool pool;
    int pool_ready;

    /* shared by every picture of the stream */
    EnvideoMap *history, *rc_process, *rcdata, *coloc;
    /* motion-estimation predictors, written by one picture and read by the next */
    EnvideoMap *mepred[2];
    int mepred_cur;

    int    coded_width, coded_height;  /* 16-aligned */
    int    recon_pitch;
    size_t recon_luma_size, recon_size, bitstream_size, history_size;

    /*
     * Status, bitstream and reconstruction buffers of finished pictures, kept for the next
     * ones: creating and clearing them per picture cost more kernel time than the encode
     * (run s25: 1080p limited to 30 fps)
     */
    struct { EnvideoMap *status, *bitstream, *recon; } spare[16];
    int nb_spare;
} FFEnvideoEncodeContext;

static inline void *ff_envideo_encode_codec_priv(FFHWBaseEncodePicture *pic)
{
    return (FFEnvideoEncodePicture *)pic->priv + 1;
}

/**
 * Open the envideo device's NVENC channel and allocate the stream's buffers for a picture
 * of coded_width x coded_height (multiples of 16), with 'mepred_units' predictor entries
 * per row ('mepred_rows' rows); then hw_base_encode's GOP structure (P only, one reference).
 */
int ff_envideo_encode_init(AVCodecContext *avctx, const FFEnvideoEncodeType *codec,
                           int coded_width, int coded_height,
                           int mepred_units, int mepred_rows);
int ff_envideo_encode_close(AVCodecContext *avctx);
/* a zeroed buffer of 'size' bytes, mapped for the CPU and pinned to the NVENC channel */
EnvideoMap *ff_envideo_encode_new_map(FFEnvideoEncodeContext *ctx, size_t size);
void ff_envideo_encode_free_map(EnvideoMap **m);
int ff_envideo_encode_receive_packet(AVCodecContext *avctx, AVPacket *pkt);
/* write the codec's parameter sets as extradata when the caller asks for global headers */
int ff_envideo_encode_write_extradata(AVCodecContext *avctx, size_t max_len);

#endif /* AVCODEC_ENVIDEO_ENCODE_H */
