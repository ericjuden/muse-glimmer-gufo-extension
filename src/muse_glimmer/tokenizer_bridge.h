// SPDX-License-Identifier: Apache-2.0
// Adapted from mecattaf/hy-memory-gufo-extension @ 8f420cae
// (src/hymemory/tokenizer_bridge.h, Apache-2.0). Changes: names renamed to
// muse_glimmer.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct MuseGlimmerTokenizerHandle MuseGlimmerTokenizerHandle;
typedef struct {
  uint8_t* data;
  size_t len;
  size_t capacity;
} MuseGlimmerBytes;
typedef struct {
  int32_t* data;
  size_t len;
  size_t capacity;
} MuseGlimmerIds;
MuseGlimmerTokenizerHandle* muse_glimmer_tokenizer_open(const uint8_t*, size_t,
                                                        MuseGlimmerBytes*);
MuseGlimmerTokenizerHandle* muse_glimmer_tokenizer_open_gguf(
    const uint8_t* dir, size_t dir_len, const uint8_t* chat_template,
    size_t chat_template_len, uint32_t bos_id, const uint32_t* eos_ids,
    size_t eos_count, MuseGlimmerBytes* error);
void muse_glimmer_tokenizer_close(MuseGlimmerTokenizerHandle*);
void muse_glimmer_bytes_free(MuseGlimmerBytes);
void muse_glimmer_ids_free(MuseGlimmerIds);
int muse_glimmer_tokenizer_encode(const MuseGlimmerTokenizerHandle*,
                                  const uint8_t*, size_t, int, MuseGlimmerIds*,
                                  MuseGlimmerBytes*);
int muse_glimmer_tokenizer_decode(const MuseGlimmerTokenizerHandle*,
                                  const int32_t*, size_t, int,
                                  MuseGlimmerBytes*, MuseGlimmerBytes*);
uint32_t muse_glimmer_tokenizer_vocab_size(const MuseGlimmerTokenizerHandle*);
int32_t muse_glimmer_tokenizer_token_id(const MuseGlimmerTokenizerHandle*,
                                        const uint8_t*, size_t);
int muse_glimmer_tokenizer_is_stop(const MuseGlimmerTokenizerHandle*, int32_t);
int muse_glimmer_tokenizer_piece(const MuseGlimmerTokenizerHandle*, uint32_t,
                                 MuseGlimmerBytes*, MuseGlimmerBytes*);
int muse_glimmer_tokenizer_render(const MuseGlimmerTokenizerHandle*,
                                  const uint8_t*, size_t, MuseGlimmerBytes*,
                                  MuseGlimmerBytes*);
#ifdef __cplusplus
}
#endif
