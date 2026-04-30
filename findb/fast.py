"""Optimized FINd hash path.

Assumptions: optimizations live here only, keeping `findb.baseline` as the
unchanging reference. RGB-to-luminance extraction and the upstream box filter
are vectorized while preserving the baseline's row-stride indexing quirk.
"""

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import as_strided

from findb.baseline import FINDHasher


class FastFINDHasher(FINDHasher):
    """Optimized FINd hasher with the baseline algorithm kept intact.

    The class inherits all non-bottleneck stages from ``FINDHasher`` and only
    replaces the two profile-heavy operations identified in the benchmark:
    RGB-to-luminance conversion and box filtering. Keeping the inheritance
    boundary this narrow makes the correctness tests meaningful: any hash
    difference between baseline and fast is caused by these optimized methods.
    """

    def fill_float_luma_from_buffer_image(self, image, luma):
        """Fill the baseline row-major luminance buffer with NumPy arithmetic."""
        rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
        luma_values = (
            self.luma_from_r_coeff * rgb[:, :, 0]
            + self.luma_from_g_coeff * rgb[:, :, 1]
            + self.luma_from_b_coeff * rgb[:, :, 2]
        )
        luma[:] = luma_values.reshape(-1).tolist()

    @classmethod
    def box_filter(cls, input_, output, rows, cols, row_win, col_win):
        """Apply FINd's box filter while preserving baseline indexing.

        The reference implementation indexes flattened images as
        ``row * rows + col`` inside the filter, even though the luminance
        buffer itself was written as ``row * cols + col``. That row-stride
        behaviour is unusual, but it is part of the shipped hash contract.
        The vectorized path therefore models the same memory view with
        ``as_strided`` instead of silently switching to cleaner indexing.
        """
        last_quirk_index = (rows - 1) * rows + (cols - 1)
        if (
            rows <= 0
            or cols <= 0
            or last_quirk_index >= len(input_)
            or last_quirk_index >= len(output)
        ):
            # Preserve the reference failure mode for shapes where the
            # row-stride view would address outside the flattened buffer.
            return FINDHasher.box_filter(input_, output, rows, cols, row_win, col_win)

        input_values = np.asarray(input_, dtype=np.float64)
        item_stride = input_values.strides[0]
        input_matrix = as_strided(
            input_values,
            shape=(rows, cols),
            strides=(rows * item_stride, item_stride),
            writeable=False,
        )

        half_col_win = int((col_win + 2) / 2)
        half_row_win = int((row_win + 2) / 2)
        totals = np.zeros((rows, cols), dtype=np.float64)

        # Shift-and-accumulate the valid overlapping windows. This keeps the
        # same addition order for each offset while replacing the nested
        # per-pixel neighbourhood loops that dominated the baseline profile.
        for row_offset in range(-half_row_win, half_row_win):
            if row_offset < 0:
                out_rows = slice(-row_offset, rows)
                in_rows = slice(0, rows + row_offset)
            else:
                out_rows = slice(0, rows - row_offset)
                in_rows = slice(row_offset, rows)
            if out_rows.stop <= out_rows.start:
                continue

            for col_offset in range(-half_col_win, half_col_win):
                if col_offset < 0:
                    out_cols = slice(-col_offset, cols)
                    in_cols = slice(0, cols + col_offset)
                else:
                    out_cols = slice(0, cols - col_offset)
                    in_cols = slice(col_offset, cols)
                if out_cols.stop <= out_cols.start:
                    continue

                totals[out_rows, out_cols] += input_matrix[in_rows, in_cols]

        row_numbers = np.arange(rows)
        col_numbers = np.arange(cols)
        row_counts = np.minimum(rows, row_numbers + half_row_win) - np.maximum(
            0, row_numbers - half_row_win
        )
        col_counts = np.minimum(cols, col_numbers + half_col_win) - np.maximum(
            0, col_numbers - half_col_win
        )
        filtered = totals / (row_counts[:, None] * col_counts[None, :])

        if rows == cols:
            # Square images have the same row-major and row-stride layout.
            output[:] = filtered.reshape(-1).tolist()
            return None

        # For non-square images, write results back using the same row-stride
        # output positions as the reference implementation.
        output_indices = (
            np.arange(rows)[:, None] * rows + np.arange(cols)[None, :]
        ).reshape(-1)
        for index, value in zip(output_indices, filtered.reshape(-1), strict=True):
            output[int(index)] = float(value)
        return None


_HASHER = FastFINDHasher()


def hash_image(path: str) -> str:
    """Return the optimized 64-character FINd hash for an image path.

    The optimized path preserves the reference hash contract while replacing
    the profiled bottleneck operations. It returns the same 256-bit hash as
    ``findb.baseline.hash_image`` for supported images.
    """
    return _HASHER.from_file(Path(path))
