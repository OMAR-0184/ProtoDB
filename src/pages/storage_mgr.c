#include "storage_mgr.h"
#include <fcntl.h>
#include <unistd.h>
#include <string.h>
#include <stdio.h>
#include <sys/stat.h>
#include <errno.h>
#include <stdlib.h>

static int pread_all(int fd, void *buf, size_t count, off_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t total = 0;
    while (total < count) {
        ssize_t n = pread(fd, dst + total, count - total, offset + (off_t)total);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return -1;
        }
        if (n == 0)
            return -1;
        total += (size_t)n;
    }
    return 0;
}

static int pwrite_all(int fd, const void *buf, size_t count, off_t offset) {
    const uint8_t *src = (const uint8_t *)buf;
    size_t total = 0;
    while (total < count) {
        ssize_t n = pwrite(fd, src + total, count - total, offset + (off_t)total);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return -1;
        }
        if (n == 0)
            return -1;
        total += (size_t)n;
    }
    return 0;
}

static int flush_meta(StorageManager *sm) {
    uint8_t buf[PAGE_SIZE];
    memset(buf, 0, PAGE_SIZE);

    PageHeader ph = {
        .page_id        = META_PAGE_ID,
        .num_slots      = 0,
        .free_space_end = PAGE_SIZE,
        .page_type      = PAGE_TYPE_META,
    };
    memcpy(buf, &ph, sizeof(PageHeader));
    memcpy(buf + PAGE_DATA_OFFSET, &sm->meta, sizeof(MetaPageHeader));

    return pwrite_all(sm->fd, buf, PAGE_SIZE, 0);
}

static int load_meta(StorageManager *sm, off_t file_size) {
    uint8_t buf[PAGE_SIZE];

    if (pread_all(sm->fd, buf, PAGE_SIZE, 0) < 0)
        return -1;

    memcpy(&sm->meta, buf + PAGE_DATA_OFFSET, sizeof(MetaPageHeader));

    if (sm->meta.magic != PROTO_MAGIC) {
        fprintf(stderr, "storage_open: invalid magic 0x%X (expected 0x%X)\n",
                sm->meta.magic, PROTO_MAGIC);
        return -1;
    }

    if (sm->meta.schema_version != SCHEMA_VERSION) {
        fprintf(stderr, "storage_open: unsupported schema version %u (expected %u)\n",
                sm->meta.schema_version, SCHEMA_VERSION);
        return -1;
    }

    uint64_t file_pages = (uint64_t)file_size / PAGE_SIZE;
    if (sm->meta.page_count == 0 || (uint64_t)sm->meta.page_count > file_pages) {
        fprintf(stderr, "storage_open: invalid page_count %u for file size %lld\n",
                sm->meta.page_count, (long long)file_size);
        return -1;
    }

    if (sm->meta.free_list_head != INVALID_PAGE_ID &&
        (sm->meta.free_list_head == META_PAGE_ID ||
         sm->meta.free_list_head >= sm->meta.page_count)) {
        fprintf(stderr, "storage_open: corrupt free_list_head %u\n",
                sm->meta.free_list_head);
        return -1;
    }

    return 0;
}

int storage_open(StorageManager *sm, const char *path) {
    if (!sm || !path)
        return -1;

    memset(sm, 0, sizeof(StorageManager));
    sm->fd = -1;

    size_t len = strlen(path);
    if (len >= sizeof(sm->filepath)) {
        fprintf(stderr, "storage_open: path too long\n");
        return -1;
    }
    memcpy(sm->filepath, path, len + 1);

    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
        perror("storage_open");
        return -1;
    }
    sm->fd = fd;

    struct stat st;
    if (fstat(fd, &st) < 0) {
        perror("storage_open: fstat");
        close(fd);
        sm->fd = -1;
        return -1;
    }

    if (st.st_size == 0) {
        sm->meta.magic          = PROTO_MAGIC;
        sm->meta.schema_version = SCHEMA_VERSION;
        sm->meta.page_count     = 1;
        sm->meta.free_list_head = INVALID_PAGE_ID;
        sm->meta.root_index_pid = INVALID_PAGE_ID;
        sm->meta.root_index_type= 0;
        sm->meta.root_meta_store_pid = INVALID_PAGE_ID;

        if (ftruncate(fd, PAGE_SIZE) < 0) {
            perror("storage_open: ftruncate");
            close(fd);
            sm->fd = -1;
            return -1;
        }

        if (flush_meta(sm) < 0) {
            close(fd);
            sm->fd = -1;
            return -1;
        }
    } else {
        if ((uint64_t)st.st_size < PAGE_SIZE || st.st_size % PAGE_SIZE != 0) {
            fprintf(stderr, "storage_open: corrupt file size %lld\n", (long long)st.st_size);
            close(fd);
            sm->fd = -1;
            return -1;
        }

        if (load_meta(sm, st.st_size) < 0) {
            close(fd);
            sm->fd = -1;
            return -1;
        }
    }

    return 0;
}

int storage_close(StorageManager *sm) {
    if (!sm || sm->fd < 0)
        return -1;

    if (flush_meta(sm) < 0) {
        close(sm->fd);
        sm->fd = -1;
        return -1;
    }

    fsync(sm->fd);
    close(sm->fd);
    sm->fd = -1;
    return 0;
}

int storage_read_page(StorageManager *sm, page_id_t page_id, Page *p) {
    if (!sm || !p || sm->fd < 0 || page_id >= sm->meta.page_count)
        return -1;

    off_t offset = (off_t)page_id * PAGE_SIZE;
    if (pread_all(sm->fd, p->data, PAGE_SIZE, offset) < 0)
        return -1;

    p->id        = page_id;
    p->pin_count = 0;
    p->is_dirty  = false;
    return 0;
}

int storage_write_page(StorageManager *sm, page_id_t page_id, Page *p) {
    if (!sm || !p || sm->fd < 0 || page_id >= sm->meta.page_count)
        return -1;

    off_t offset = (off_t)page_id * PAGE_SIZE;
    return pwrite_all(sm->fd, p->data, PAGE_SIZE, offset);
}

int storage_allocate_page(StorageManager *sm, page_id_t *out) {
    if (!sm || !out || sm->fd < 0)
        return -1;

    if (sm->meta.free_list_head != INVALID_PAGE_ID) {
        page_id_t reuse_id = sm->meta.free_list_head;
        if (reuse_id == META_PAGE_ID || reuse_id >= sm->meta.page_count)
            return -1;

        uint8_t buf[PAGE_SIZE];
        off_t offset = (off_t)reuse_id * PAGE_SIZE;
        if (pread_all(sm->fd, buf, PAGE_SIZE, offset) < 0)
            return -1;

        page_id_t next_free;
        memcpy(&next_free, buf + PAGE_DATA_OFFSET, sizeof(page_id_t));
        if (next_free != INVALID_PAGE_ID &&
            (next_free == META_PAGE_ID || next_free >= sm->meta.page_count))
            return -1;

        sm->meta.free_list_head = next_free;
        if (flush_meta(sm) < 0) {
            sm->meta.free_list_head = reuse_id;
            return -1;
        }

        memset(buf, 0, PAGE_SIZE);
        PageHeader ph = {
            .page_id        = reuse_id,
            .num_slots      = 0,
            .free_space_end = PAGE_SIZE,
            .page_type      = PAGE_TYPE_FREE,
        };
        memcpy(buf, &ph, sizeof(PageHeader));
        if (pwrite_all(sm->fd, buf, PAGE_SIZE, offset) < 0) {
            /* Restore next_free link if initialization write fails */
            memcpy(buf + PAGE_DATA_OFFSET, &next_free, sizeof(page_id_t));
            sm->meta.free_list_head = reuse_id;
            (void)flush_meta(sm);
            return -1;
        }

        *out = reuse_id;
        return 0;
    }

    if (sm->meta.page_count >= INVALID_PAGE_ID)
        return -1;

    page_id_t new_id = sm->meta.page_count;
    off_t new_size = (off_t)(new_id + 1) * PAGE_SIZE;

    if (ftruncate(sm->fd, new_size) < 0) {
        perror("storage_allocate_page: ftruncate");
        return -1;
    }

    uint8_t buf[PAGE_SIZE];
    memset(buf, 0, PAGE_SIZE);
    PageHeader ph = {
        .page_id        = new_id,
        .num_slots      = 0,
        .free_space_end = PAGE_SIZE,
        .page_type      = PAGE_TYPE_FREE,
    };
    memcpy(buf, &ph, sizeof(PageHeader));
    if (pwrite_all(sm->fd, buf, PAGE_SIZE, (off_t)new_id * PAGE_SIZE) < 0) {
        (void)ftruncate(sm->fd, (off_t)new_id * PAGE_SIZE);
        return -1;
    }

    sm->meta.page_count = new_id + 1;
    if (flush_meta(sm) < 0) {
        sm->meta.page_count = new_id;
        (void)ftruncate(sm->fd, (off_t)new_id * PAGE_SIZE);
        return -1;
    }

    *out = new_id;
    return 0;
}

static bool is_page_in_free_list(StorageManager *sm, page_id_t page_id) {
    page_id_t cur = sm->meta.free_list_head;
    page_id_t steps = 0;

    while (cur != INVALID_PAGE_ID && steps < sm->meta.page_count) {
        if (cur == page_id)
            return true;
        if (cur == META_PAGE_ID || cur >= sm->meta.page_count)
            return true;

        page_id_t next_free = INVALID_PAGE_ID;
        off_t offset = (off_t)cur * PAGE_SIZE + (off_t)PAGE_DATA_OFFSET;
        if (pread_all(sm->fd, &next_free, sizeof(page_id_t), offset) < 0)
            return true;

        cur = next_free;
        steps++;
    }

    return cur != INVALID_PAGE_ID;
}

int storage_deallocate_page(StorageManager *sm, page_id_t page_id) {
    if (!sm || sm->fd < 0 || page_id == META_PAGE_ID || page_id >= sm->meta.page_count)
        return -1;

    if (is_page_in_free_list(sm, page_id))
        return -1;

    uint8_t buf[PAGE_SIZE];
    memset(buf, 0, PAGE_SIZE);

    PageHeader ph = {
        .page_id        = page_id,
        .num_slots      = 0,
        .free_space_end = PAGE_SIZE,
        .page_type      = PAGE_TYPE_FREE,
    };
    memcpy(buf, &ph, sizeof(PageHeader));

    page_id_t old_head = sm->meta.free_list_head;
    memcpy(buf + PAGE_DATA_OFFSET, &old_head, sizeof(page_id_t));

    off_t offset = (off_t)page_id * PAGE_SIZE;
    if (pwrite_all(sm->fd, buf, PAGE_SIZE, offset) < 0)
        return -1;

    sm->meta.free_list_head = page_id;
    if (flush_meta(sm) < 0) {
        sm->meta.free_list_head = old_head;
        return -1;
    }

    return 0;
}

page_id_t storage_num_pages(StorageManager *sm) {
    if (!sm)
        return 0;
    return sm->meta.page_count;
}

int storage_read_pages(StorageManager *sm, page_id_t start, uint32_t count, Page *pages) {
    if (!sm || !pages || sm->fd < 0 || count == 0)
        return -1;

    if (start >= sm->meta.page_count || count > sm->meta.page_count - start)
        return -1;

    if ((size_t)count > SIZE_MAX / PAGE_SIZE)
        return -1;

    /* Single pread for the entire contiguous range */
    size_t total_bytes = (size_t)count * PAGE_SIZE;
    uint8_t *bulk_buf = malloc(total_bytes);
    if (!bulk_buf)
        return -1;

    off_t offset = (off_t)start * PAGE_SIZE;
    if (pread_all(sm->fd, bulk_buf, total_bytes, offset) < 0) {
        free(bulk_buf);
        return -1;
    }

    for (uint32_t i = 0; i < count; i++) {
        memcpy(pages[i].data, bulk_buf + (size_t)i * PAGE_SIZE, PAGE_SIZE);
        pages[i].id        = start + i;
        pages[i].pin_count = 0;
        pages[i].is_dirty  = false;
    }

    free(bulk_buf);
    return 0;
}
