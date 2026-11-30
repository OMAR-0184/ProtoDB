#include "page.h"
#include <string.h>
#include <stdlib.h>

void page_init(Page *p, page_id_t id, uint8_t page_type) {
    if (!p)
        return;

    p->id = id;
    p->pin_count = 0;
    p->is_dirty = false;
    memset(p->data, 0, PAGE_SIZE);

    PageHeader *hdr = page_get_header(p);
    hdr->page_id        = id;
    hdr->num_slots      = 0;
    hdr->free_space_end = PAGE_SIZE;
    hdr->page_type      = page_type;
}

uint16_t page_free_space(Page *p) {
    if (!p)
        return 0;

    PageHeader *hdr = page_get_header(p);
    size_t slot_array_end = PAGE_DATA_OFFSET + (size_t)hdr->num_slots * SLOT_SIZE;

    if (hdr->free_space_end <= slot_array_end)
        return 0;

    return (uint16_t)(hdr->free_space_end - slot_array_end);
}

static int32_t find_reusable_slot(Page *p) {
    PageHeader *hdr = page_get_header(p);
    for (uint16_t i = 0; i < hdr->num_slots; i++) {
        SlotEntry *s = page_get_slot(p, i);
        if (s->offset == 0 && s->length == 0)
            return (int32_t)i;
    }
    return -1;
}

int page_insert_record(Page *p, const void *data, uint16_t len, uint16_t *slot_out) {
    if (!p || !data || !slot_out || len == 0)
        return -1;

    PageHeader *hdr = page_get_header(p);
    int32_t reuse_slot = find_reusable_slot(p);
    size_t needed = (reuse_slot >= 0) ? (size_t)len : (size_t)len + SLOT_SIZE;

    if (page_free_space(p) < needed) {
        page_compact(p);
        reuse_slot = find_reusable_slot(p);
        needed = (reuse_slot >= 0) ? (size_t)len : (size_t)len + SLOT_SIZE;
        if (page_free_space(p) < needed)
            return -1;
    }

    hdr->free_space_end -= len;
    memcpy(p->data + hdr->free_space_end, data, len);

    SlotEntry *slot;
    if (reuse_slot >= 0) {
        slot = page_get_slot(p, (uint16_t)reuse_slot);
        *slot_out = (uint16_t)reuse_slot;
    } else {
        slot = page_get_slot(p, hdr->num_slots);
        *slot_out = hdr->num_slots;
        hdr->num_slots++;
    }

    slot->offset = hdr->free_space_end;
    slot->length = len;
    return 0;
}

int page_get_record(Page *p, uint16_t slot_index, uint8_t **out, uint16_t *len_out) {
    if (!p || !out || !len_out)
        return -1;

    PageHeader *hdr = page_get_header(p);
    if (slot_index >= hdr->num_slots)
        return -1;

    SlotEntry *s = page_get_slot(p, slot_index);
    if (s->offset == 0 && s->length == 0)
        return -1;

    if (s->offset < PAGE_DATA_OFFSET || (size_t)s->offset + s->length > PAGE_SIZE)
        return -1;

    *out = p->data + s->offset;
    *len_out = s->length;
    return 0;
}

int page_delete_record(Page *p, uint16_t slot_index) {
    if (!p)
        return -1;

    PageHeader *hdr = page_get_header(p);
    if (slot_index >= hdr->num_slots)
        return -1;

    SlotEntry *s = page_get_slot(p, slot_index);
    if (s->offset == 0 && s->length == 0)
        return -1;

    s->offset = 0;
    s->length = 0;
    return 0;
}

void page_compact(Page *p) {
    if (!p)
        return;

    PageHeader *hdr = page_get_header(p);
    if (hdr->num_slots == 0)
        return;

    uint8_t tmp[PAGE_SIZE];
    uint16_t write_pos = PAGE_SIZE;

    for (uint16_t i = 0; i < hdr->num_slots; i++) {
        SlotEntry *s = page_get_slot(p, i);
        if (s->offset == 0 && s->length == 0)
            continue;

        if (s->length > write_pos - PAGE_DATA_OFFSET ||
            (size_t)s->offset + s->length > PAGE_SIZE)
            continue;

        write_pos -= s->length;
        memcpy(tmp + write_pos, p->data + s->offset, s->length);
        s->offset = write_pos;
    }

    if (write_pos < PAGE_SIZE)
        memcpy(p->data + write_pos, tmp + write_pos, PAGE_SIZE - write_pos);

    hdr->free_space_end = write_pos;
}

int page_update_record(Page *p, uint16_t slot_index, const void *data, uint16_t len) {
    if (!p || !data || len == 0)
        return -1;

    PageHeader *hdr = page_get_header(p);
    if (slot_index >= hdr->num_slots)
        return -1;

    SlotEntry *s = page_get_slot(p, slot_index);
    if (s->offset == 0 && s->length == 0)
        return -1;

    if (len <= s->length) {
        memmove(p->data + s->offset, data, len);
        s->length = len;
        return 0;
    }

    if (page_free_space(p) < len) {
        size_t live_bytes = PAGE_DATA_OFFSET + (size_t)hdr->num_slots * SLOT_SIZE + len;
        for (uint16_t i = 0; i < hdr->num_slots; i++) {
            if (i == slot_index)
                continue;
            SlotEntry *other = page_get_slot(p, i);
            if (other->offset == 0 && other->length == 0)
                continue;
            live_bytes += other->length;
        }
        if (live_bytes > PAGE_SIZE)
            return -1;

        s->offset = 0;
        s->length = 0;
        page_compact(p);
        if (page_free_space(p) < len)
            return -1;
    }

    hdr->free_space_end -= len;
    memmove(p->data + hdr->free_space_end, data, len);
    s->offset = hdr->free_space_end;
    s->length = len;
    return 0;
}
