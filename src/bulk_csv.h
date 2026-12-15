#ifndef INTERFEROMATIC_BULK_CSV_H
#define INTERFEROMATIC_BULK_CSV_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Append ``sample,amplitude`` rows to an open file descriptor.
 *
 * ``codes`` is little-endian int16, ``n`` samples, whose first sample index
 * is ``start_index`` (0 for the start of a record). Amplitude is volts:
 *
 *   ((sample_offset - code) / sample_resolution) * (input_range_mv / 2000)
 *   + dc_offset_mv / 1000
 *
 * A sample_resolution of 0 is treated as 1. The decimal point is always
 * ``.``, independent of the process locale. Returns the number of bytes
 * written, or -1 with errno set.
 */
int64_t bulk_csv_write_rows(int fd,
                            const int16_t *codes,
                            int64_t n,
                            int64_t start_index,
                            double sample_offset,
                            double sample_resolution,
                            double input_range_mv,
                            double dc_offset_mv);

#ifdef __cplusplus
}
#endif

#endif
