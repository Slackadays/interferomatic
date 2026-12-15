/* Format a bulk record as CSV text.

Rows used to be built in Python, one sample at a time. This helper keeps
the same volts scale and %.10g amplitude. std::to_chars (general, 10
significant digits) matches that text and is not affected by LC_NUMERIC, so
the decimal point stays '.'. Several cores format slices of one call, then
the slices are written in order.
*/

#include "bulk_csv.h"

#include <charconv>
#include <cstring>
#include <errno.h>
#include <memory>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t kLineBudget = 64;
constexpr int kMaxThreads = 8;
constexpr int64_t kMinSamplesPerThread = 16384;

char *put_i64(char *p, int64_t value) {
    char tmp[24];
    char *end = tmp + sizeof tmp;
    char *cursor = end;
    uint64_t magnitude =
        value < 0 ? (uint64_t)0 - (uint64_t)value : (uint64_t)value;
    do {
        *--cursor = (char)('0' + (magnitude % 10));
        magnitude /= 10;
    } while (magnitude != 0);
    if (value < 0) {
        *--cursor = '-';
    }
    size_t digits = (size_t)(end - cursor);
    memcpy(p, cursor, digits);
    return p + digits;
}

struct Slice {
    const int16_t *codes;
    int64_t count;
    int64_t start_index;
    double sample_offset;
    double resolution;
    double scale;
    double dc;
    char *buf;
    size_t cap;
    size_t used;
    int error;
};

void format_slice(Slice *slice) {
    char *cursor = slice->buf;
    char *end = slice->buf + slice->cap;
    for (int64_t i = 0; i < slice->count; i++) {
        if ((size_t)(end - cursor) < kLineBudget) {
            slice->error = EMSGSIZE;
            return;
        }
        double volts = ((slice->sample_offset - (double)slice->codes[i]) /
                        slice->resolution) *
                           slice->scale +
                       slice->dc;
        cursor = put_i64(cursor, slice->start_index + i);
        *cursor++ = ',';
        std::to_chars_result result = std::to_chars(
            cursor, end - 1, volts, std::chars_format::general, 10);
        if (result.ec != std::errc()) {
            slice->error = EMSGSIZE;
            return;
        }
        cursor = result.ptr;
        *cursor++ = '\n';
    }
    slice->used = (size_t)(cursor - slice->buf);
}

int write_full(int fd, const char *buf, size_t count) {
    while (count > 0) {
        ssize_t wrote = write(fd, buf, count);
        if (wrote < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (wrote == 0) {
            errno = EIO;
            return -1;
        }
        buf += wrote;
        count -= (size_t)wrote;
    }
    return 0;
}

int thread_count_for(int64_t count) {
    unsigned cores = std::thread::hardware_concurrency();
    if (cores < 1) {
        cores = 1;
    }
    if (cores > (unsigned)kMaxThreads) {
        cores = (unsigned)kMaxThreads;
    }
    int64_t by_work = count / kMinSamplesPerThread;
    if (by_work < 1) {
        by_work = 1;
    }
    if (by_work < (int64_t)cores) {
        cores = (unsigned)by_work;
    }
    return (int)cores;
}

int64_t format_and_write(int fd,
                         const int16_t *codes,
                         int64_t count,
                         int64_t start_index,
                         double sample_offset,
                         double resolution,
                         double scale,
                         double dc) {
    int threads = thread_count_for(count);
    std::vector<std::unique_ptr<char[]>> storage((size_t)threads);
    std::vector<Slice> slices((size_t)threads);
    for (int t = 0; t < threads; t++) {
        int64_t begin = count * t / threads;
        int64_t end = count * (t + 1) / threads;
        int64_t slice_count = end - begin;
        size_t bytes = (size_t)slice_count * kLineBudget;
        storage[(size_t)t].reset(new char[bytes]);
        Slice &slice = slices[(size_t)t];
        slice.codes = codes + begin;
        slice.count = slice_count;
        slice.start_index = start_index + begin;
        slice.sample_offset = sample_offset;
        slice.resolution = resolution;
        slice.scale = scale;
        slice.dc = dc;
        slice.buf = storage[(size_t)t].get();
        slice.cap = bytes;
        slice.used = 0;
        slice.error = 0;
    }

    if (threads == 1) {
        format_slice(&slices[0]);
    } else {
        std::vector<std::thread> pool;
        pool.reserve((size_t)threads);
        try {
            for (int t = 0; t < threads; t++) {
                pool.emplace_back(format_slice, &slices[(size_t)t]);
            }
        } catch (...) {
            for (std::thread &worker : pool) {
                if (worker.joinable()) {
                    worker.join();
                }
            }
            throw;
        }
        for (std::thread &worker : pool) {
            worker.join();
        }
    }

    int64_t total = 0;
    for (const Slice &slice : slices) {
        if (slice.error != 0) {
            errno = slice.error;
            return -1;
        }
    }
    for (const Slice &slice : slices) {
        if (slice.used == 0) {
            continue;
        }
        if (write_full(fd, slice.buf, slice.used) < 0) {
            return -1;
        }
        total += (int64_t)slice.used;
    }
    return total;
}

}  // namespace

extern "C" int64_t bulk_csv_write_rows(int fd,
                                       const int16_t *codes,
                                       int64_t count,
                                       int64_t start_index,
                                       double sample_offset,
                                       double sample_resolution,
                                       double input_range_mv,
                                       double dc_offset_mv) {
    double resolution = sample_resolution;
    if (count < 0 || fd < 0 || (count > 0 && codes == NULL)) {
        errno = EINVAL;
        return -1;
    }
    if (count == 0) {
        return 0;
    }
    if (resolution == 0.0) {
        resolution = 1.0;
    }
    try {
        return format_and_write(fd,
                                codes,
                                count,
                                start_index,
                                sample_offset,
                                resolution,
                                input_range_mv / 2000.0,
                                dc_offset_mv / 1000.0);
    } catch (const std::bad_alloc &) {
        errno = ENOMEM;
        return -1;
    } catch (...) {
        errno = EAGAIN;
        return -1;
    }
}
