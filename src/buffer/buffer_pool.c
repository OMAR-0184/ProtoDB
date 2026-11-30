#include "buffer_pool.h"
#include "../wal/wal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t hash_page_id(page_id_t id, uint32_t capacity) {
  uint32_t h = id * 2654435769u;
  return h & (capacity - 1);
}

static int32_t pt_lookup(BufferPool *bp, page_id_t page_id) {
  uint32_t idx = hash_page_id(page_id, bp->pt_capacity);

  for (uint32_t i = 0; i < bp->pt_capacity; i++) {
    uint32_t slot = (idx + i) & (bp->pt_capacity - 1);
    if (bp->pt_keys[slot] == BP_EMPTY_SLOT)
      return -1;
    if (bp->pt_keys[slot] == page_id)
      return bp->pt_vals[slot];
  }
  return -1;
}

static void pt_insert(BufferPool *bp, page_id_t page_id, int32_t frame_id) {
  uint32_t idx = hash_page_id(page_id, bp->pt_capacity);

  for (uint32_t i = 0; i < bp->pt_capacity; i++) {
    uint32_t slot = (idx + i) & (bp->pt_capacity - 1);
    if (bp->pt_keys[slot] == BP_EMPTY_SLOT) {
      bp->pt_keys[slot] = page_id;
      bp->pt_vals[slot] = frame_id;
      return;
    }
    if (bp->pt_keys[slot] == page_id) {
      bp->pt_vals[slot] = frame_id;
      return;
    }
  }
}

static void pt_remove(BufferPool *bp, page_id_t page_id) {
  uint32_t idx = hash_page_id(page_id, bp->pt_capacity);

  for (uint32_t i = 0; i < bp->pt_capacity; i++) {
    uint32_t slot = (idx + i) & (bp->pt_capacity - 1);
    if (bp->pt_keys[slot] == BP_EMPTY_SLOT)
      return;
    if (bp->pt_keys[slot] == page_id) {
      bp->pt_keys[slot] = BP_EMPTY_SLOT;
      bp->pt_vals[slot] = -1;

      uint32_t next = (slot + 1) & (bp->pt_capacity - 1);
      while (bp->pt_keys[next] != BP_EMPTY_SLOT) {
        page_id_t k = bp->pt_keys[next];
        int32_t v = bp->pt_vals[next];
        bp->pt_keys[next] = BP_EMPTY_SLOT;
        bp->pt_vals[next] = -1;
        pt_insert(bp, k, v);
        next = (next + 1) & (bp->pt_capacity - 1);
      }
      return;
    }
  }
}

static int32_t clock_find_victim(BufferPool *bp) {
  uint32_t max_sweeps = 2 * bp->num_frames;

  for (uint32_t i = 0; i < max_sweeps; i++) {
    uint32_t frame = bp->clock_hand;
    bp->clock_hand = (bp->clock_hand + 1) % bp->num_frames;

    if (bp->frames[frame].pin_count > 0)
      continue;

    if (bp->ref_bits[frame]) {
      bp->ref_bits[frame] = false;
    } else {
      return (int32_t)frame;
    }
  }

  return -1;
}

int bp_init(BufferPool *bp, StorageManager *sm, uint32_t num_frames) {
  if (!bp || !sm || num_frames == 0 || num_frames > (1u << 30))
    return -1;

  memset(bp, 0, sizeof(BufferPool));
  bp->sm = sm;
  bp->wal = NULL;
  bp->num_frames = num_frames;
  bp->clock_hand = 0;
  bp->hits = 0;
  bp->misses = 0;

  uint32_t cap = 1;
  uint32_t target = num_frames * 2;
  while (cap < target)
    cap <<= 1;
  bp->pt_capacity = cap;

  bp->frames = calloc(num_frames, sizeof(Page));
  bp->ref_bits = calloc(num_frames, sizeof(bool));
  bp->pt_keys = malloc(cap * sizeof(page_id_t));
  bp->pt_vals = malloc(cap * sizeof(int32_t));

  if (!bp->frames || !bp->ref_bits || !bp->pt_keys || !bp->pt_vals) {
    free(bp->frames);
    free(bp->ref_bits);
    free(bp->pt_keys);
    free(bp->pt_vals);
    memset(bp, 0, sizeof(BufferPool));
    return -1;
  }

  for (uint32_t i = 0; i < cap; i++) {
    bp->pt_keys[i] = BP_EMPTY_SLOT;
    bp->pt_vals[i] = -1;
  }

  if (pthread_mutex_init(&bp->latch, NULL) != 0) {
    free(bp->frames);
    free(bp->ref_bits);
    free(bp->pt_keys);
    free(bp->pt_vals);
    memset(bp, 0, sizeof(BufferPool));
    return -1;
  }

  for (uint32_t i = 0; i < num_frames; i++) {
    bp->frames[i].id = INVALID_PAGE_ID;
    if (pthread_rwlock_init(&bp->frames[i].rwlatch, NULL) != 0) {
      for (uint32_t j = 0; j < i; j++)
        pthread_rwlock_destroy(&bp->frames[j].rwlatch);
      pthread_mutex_destroy(&bp->latch);
      free(bp->frames);
      free(bp->ref_bits);
      free(bp->pt_keys);
      free(bp->pt_vals);
      memset(bp, 0, sizeof(BufferPool));
      return -1;
    }
  }

  return 0;
}

void bp_destroy(BufferPool *bp) {
  if (!bp)
    return;

  if (bp->frames) {
    for (uint32_t i = 0; i < bp->num_frames; i++) {
      if (bp->sm && bp->frames[i].is_dirty &&
          bp->frames[i].id != INVALID_PAGE_ID)
        storage_write_page(bp->sm, bp->frames[i].id, &bp->frames[i]);
      pthread_rwlock_destroy(&bp->frames[i].rwlatch);
    }
  }
  pthread_mutex_destroy(&bp->latch);

  free(bp->frames);
  free(bp->ref_bits);
  free(bp->pt_keys);
  free(bp->pt_vals);
  pthread_mutex_destroy(&bp->latch);

  memset(bp, 0, sizeof(BufferPool));
}

static int32_t acquire_victim_frame(BufferPool *bp) {
  for (uint32_t i = 0; i < bp->num_frames; i++) {
    if (bp->frames[i].id == INVALID_PAGE_ID)
      return (int32_t)i;
  }

  int32_t victim = clock_find_victim(bp);
  if (victim < 0)
    return -1;

  Page *vp = &bp->frames[victim];
  if (vp->is_dirty) {
    if (storage_write_page(bp->sm, vp->id, vp) < 0)
      return -1;
    vp->is_dirty = false;
  }

  pt_remove(bp, vp->id);
  vp->id = INVALID_PAGE_ID;
  vp->pin_count = 0;
  bp->ref_bits[victim] = false;
  return victim;
}

Page *bp_fetch_page(BufferPool *bp, page_id_t page_id) {
  if (!bp || page_id == INVALID_PAGE_ID)
    return NULL;

  pthread_mutex_lock(&bp->latch);

  int32_t frame = pt_lookup(bp, page_id);
  if (frame >= 0) {
    bp->hits++;
    bp->frames[frame].pin_count++;
    bp->ref_bits[frame] = true;
    Page *p = &bp->frames[frame];
    pthread_mutex_unlock(&bp->latch);
    return p;
  }
  
  bp->misses++;

  if (page_id >= storage_num_pages(bp->sm)) {
    pthread_mutex_unlock(&bp->latch);
    return NULL;
  }

  int32_t victim = acquire_victim_frame(bp);
  if (victim < 0) {
    pthread_mutex_unlock(&bp->latch);
    return NULL;
  }

  Page *p = &bp->frames[victim];
  if (storage_read_page(bp->sm, page_id, p) < 0) {
    p->id = INVALID_PAGE_ID;
    p->pin_count = 0;
    p->is_dirty = false;
    bp->ref_bits[victim] = false;
    pthread_mutex_unlock(&bp->latch);
    return NULL;
  }

  p->pin_count = 1;
  p->is_dirty = false;
  bp->ref_bits[victim] = true;

  pt_insert(bp, page_id, victim);
  pthread_mutex_unlock(&bp->latch);
  return p;
}

int bp_unpin_page(BufferPool *bp, page_id_t page_id, bool is_dirty) {
  if (!bp || page_id == INVALID_PAGE_ID)
    return -1;

  pthread_mutex_lock(&bp->latch);

  int32_t frame = pt_lookup(bp, page_id);
  if (frame < 0) {
    pthread_mutex_unlock(&bp->latch);
    return -1;
  }

  Page *p = &bp->frames[frame];
  if (p->pin_count <= 0) {
    pthread_mutex_unlock(&bp->latch);
    return -1;
  }

  p->pin_count--;
  if (is_dirty)
    p->is_dirty = true;

  pthread_mutex_unlock(&bp->latch);
  return 0;
}

static int flush_pinned_frame_locked(BufferPool *bp, Page *p) {
  page_id_t pid = p->id;
  p->pin_count++;
  pthread_mutex_unlock(&bp->latch);

  page_rlock(p);
  int rc = storage_write_page(bp->sm, pid, p);

  pthread_mutex_lock(&bp->latch);
  if (rc == 0)
    p->is_dirty = false;
  p->pin_count--;
  pthread_mutex_unlock(&bp->latch);

  page_runlock(p);
  return rc;
}

int bp_flush_page(BufferPool *bp, page_id_t page_id) {
  if (!bp || page_id == INVALID_PAGE_ID)
    return -1;

  pthread_mutex_lock(&bp->latch);

  int32_t frame = pt_lookup(bp, page_id);
  if (frame < 0) {
    pthread_mutex_unlock(&bp->latch);
    return -1;
  }

  return flush_pinned_frame_locked(bp, &bp->frames[frame]);
}

int bp_flush_all(BufferPool *bp) {
  if (!bp)
    return -1;

  for (uint32_t i = 0; i < bp->num_frames; i++) {
    pthread_mutex_lock(&bp->latch);
    Page *p = &bp->frames[i];
    if (p->id != INVALID_PAGE_ID && p->is_dirty) {
      if (flush_pinned_frame_locked(bp, p) < 0)
        return -1;
    } else {
      pthread_mutex_unlock(&bp->latch);
    }
  }
  return 0;
}

Page *bp_new_page(BufferPool *bp, page_id_t *out) {
  if (!bp || !out)
    return NULL;

  pthread_mutex_lock(&bp->latch);

  int32_t victim = acquire_victim_frame(bp);
  if (victim < 0) {
    pthread_mutex_unlock(&bp->latch);
    return NULL;
  }

  page_id_t new_id;
  if (storage_allocate_page(bp->sm, &new_id) < 0) {
    pthread_mutex_unlock(&bp->latch);
    return NULL;
  }

  Page *p = &bp->frames[victim];
  page_init(p, new_id, PAGE_TYPE_DATA);
  p->id = new_id;
  p->pin_count = 1;
  p->is_dirty = true;
  bp->ref_bits[victim] = true;

  pt_insert(bp, new_id, victim);
  *out = new_id;
  pthread_mutex_unlock(&bp->latch);
  return p;
}

int bp_delete_page(BufferPool *bp, page_id_t page_id) {
  if (!bp || page_id == INVALID_PAGE_ID)
    return -1;

  pthread_mutex_lock(&bp->latch);
  int32_t frame = pt_lookup(bp, page_id);

  if (frame >= 0) {
    Page *p = &bp->frames[frame];
    if (p->pin_count > 0) {
      pthread_mutex_unlock(&bp->latch);
      return -1;
    }
  }

  int ret = storage_deallocate_page(bp->sm, page_id);
  if (ret == 0 && frame >= 0) {
    Page *p = &bp->frames[frame];
    pt_remove(bp, page_id);
    p->id = INVALID_PAGE_ID;
    p->is_dirty = false;
    p->pin_count = 0;
    bp->ref_bits[frame] = false;
  }

  pthread_mutex_unlock(&bp->latch);
  return ret;
}
