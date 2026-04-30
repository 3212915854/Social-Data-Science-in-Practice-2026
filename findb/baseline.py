"""Faithful FINd baseline port.

Assumptions: this module follows the supplied FINd research implementation;
no upstream Git metadata was present in the source handoff to cite a commit
SHA. DO NOT modify this module to improve performance -- improvements live in
`findb/fast.py` so the baseline remains an unchanging reference.
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image


class MatrixUtil:
    """Small matrix helpers kept close to the original research code."""

    @classmethod
    def allocate_matrix(cls, num_rows, num_cols):
        rv = [0.0] * num_rows
        for i in range(num_rows):
            rv[i] = [0.0] * num_cols
        return rv

    @classmethod
    def allocate_matrix_as_row_major_array(cls, num_rows, num_cols):
        return [0.0] * num_rows * num_cols

    @classmethod
    def torben(cls, matrix, num_rows, num_cols):
        """Return the median using the Torben selection method.

        FINd thresholds the 16x16 DCT output at its median. Keeping this
        median routine, rather than replacing it with ``numpy.median``, avoids
        changing tie behaviour in the reference implementation.
        """
        total = num_rows * num_cols
        midpoint = int((total + 1) / 2)
        min_value = max_value = matrix[0][0]

        for i in range(num_rows):
            for j in range(num_cols):
                value = matrix[i][j]
                if value < min_value:
                    min_value = value
                if value > max_value:
                    max_value = value

        while True:
            guess = float((min_value + max_value) / 2)
            less = 0
            greater = 0
            equal = 0
            max_less_than_guess = min_value
            min_greater_than_guess = max_value

            for i in range(num_rows):
                for j in range(num_cols):
                    value = matrix[i][j]
                    if value < guess:
                        less += 1
                        if value > max_less_than_guess:
                            max_less_than_guess = value
                    elif value > guess:
                        greater += 1
                        if value < min_greater_than_guess:
                            min_greater_than_guess = value
                    else:
                        equal += 1
            if less <= midpoint and greater <= midpoint:
                break
            if less > greater:
                max_value = max_less_than_guess
            else:
                min_value = min_greater_than_guess

        if less >= midpoint:
            return max_less_than_guess
        if less + equal >= midpoint:
            return guess
        return min_greater_than_guess


class FINDHasher:
    """Reference FINd implementation used as the correctness oracle.

    This class deliberately favours traceability over speed. The optimized
    implementation in ``findb.fast`` must match this class bit-for-bit before
    its runtime numbers are meaningful.
    """

    luma_from_r_coeff = 0.299
    luma_from_g_coeff = 0.587
    luma_from_b_coeff = 0.114
    find_window_size_divisor = 64

    def __init__(self):
        """Create the 16x64 DCT matrix used by the upstream implementation."""
        self.dct_matrix = self.compute_dct_matrix()

    def compute_dct_matrix(self):
        dct = [0] * 16
        for i in range(16):
            row = [0] * 64
            for j in range(64):
                row[j] = math.cos((math.pi / 2 / 64.0) * (i + 1) * (2 * j + 1))
            dct[i] = row
        return dct

    def from_file(self, filepath):
        image = Image.open(filepath)
        try:
            return self.from_image(image)
        finally:
            image.close()

    def from_image(self, image):
        """Hash an opened Pillow image through the FINd pipeline."""
        image = image.copy()
        image.thumbnail((512, 512))
        num_cols, num_rows = image.size
        buffer1 = MatrixUtil.allocate_matrix_as_row_major_array(num_rows, num_cols)
        buffer2 = MatrixUtil.allocate_matrix_as_row_major_array(num_rows, num_cols)
        buffer64x64 = MatrixUtil.allocate_matrix(64, 64)
        buffer16x64 = MatrixUtil.allocate_matrix(16, 64)
        buffer16x16 = MatrixUtil.allocate_matrix(16, 16)
        self.fill_float_luma_from_buffer_image(image, buffer1)
        return self.find_hash_256_from_float_luma(
            buffer1,
            buffer2,
            num_rows,
            num_cols,
            buffer64x64,
            buffer16x64,
            buffer16x16,
        )

    def fill_float_luma_from_buffer_image(self, image, luma):
        num_cols, num_rows = image.size
        rgb_image = image.convert("RGB")
        for i in range(num_rows):
            for j in range(num_cols):
                r, g, b = rgb_image.getpixel((j, i))
                luma[i * num_cols + j] = (
                    self.luma_from_r_coeff * r
                    + self.luma_from_g_coeff * g
                    + self.luma_from_b_coeff * b
                )

    def find_hash_256_from_float_luma(
        self,
        full_buffer1,
        full_buffer2,
        num_rows,
        num_cols,
        buffer64x64,
        buffer16x64,
        buffer16x16,
    ):
        window_size_along_rows = self.compute_box_filter_window_size(num_cols)
        window_size_along_cols = self.compute_box_filter_window_size(num_rows)

        self.box_filter(
            full_buffer1,
            full_buffer2,
            num_rows,
            num_cols,
            window_size_along_rows,
            window_size_along_cols,
        )
        full_buffer1 = full_buffer2

        self.decimate_float(full_buffer1, num_rows, num_cols, buffer64x64)
        self.dct_64_to_16(buffer64x64, buffer16x64, buffer16x16)
        return self.dct_output_to_hash(buffer16x16)

    @classmethod
    def decimate_float(cls, in_, in_num_rows, in_num_cols, out):
        for i in range(64):
            ini = int(((i + 0.5) * in_num_rows) / 64)
            for j in range(64):
                inj = int(((j + 0.5) * in_num_cols) / 64)
                out[i][j] = in_[ini * in_num_cols + inj]

    def dct_64_to_16(self, matrix_a, matrix_t, matrix_b):
        dct = self.dct_matrix

        matrix_t = [0] * 16
        for i in range(16):
            row_t = [0] * 64
            for j in range(64):
                value = 0.0
                for k in range(64):
                    value += dct[i][k] * matrix_a[k][j]
                row_t[j] = value
            matrix_t[i] = row_t

        for i in range(16):
            for j in range(16):
                value = 0.0
                for k in range(64):
                    value += matrix_t[i][k] * dct[j][k]
                matrix_b[i][j] = value

    def dct_output_to_hash(self, dct_output_16x16):
        hash_bits = np.zeros((16, 16), dtype="int")
        dct_median = MatrixUtil.torben(dct_output_16x16, 16, 16)
        for i in range(16):
            for j in range(16):
                if dct_output_16x16[i][j] > dct_median:
                    hash_bits[15 - i, 15 - j] = 1
        return _binary_array_to_hex(hash_bits.reshape((256,)))

    @classmethod
    def compute_box_filter_window_size(cls, dimension):
        return int(
            (dimension + cls.find_window_size_divisor - 1)
            / cls.find_window_size_divisor
        )

    @classmethod
    def box_filter(cls, input_, output, rows, cols, row_win, col_win):
        """Reference Python-loop box filter.

        The ``input_[k * rows + ell]`` and ``output[i * rows + j]`` indexing
        is intentionally preserved from the supplied code. It is unusual for
        flattened row-major image data, but it defines the baseline hash that
        optimized implementations must reproduce.
        """
        half_col_win = int((col_win + 2) / 2)
        half_row_win = int((row_win + 2) / 2)
        for i in range(rows):
            for j in range(cols):
                total = 0
                xmin = max(0, i - half_row_win)
                xmax = min(rows, i + half_row_win)
                ymin = max(0, j - half_col_win)
                ymax = min(cols, j + half_col_win)
                for k in range(xmin, xmax):
                    for ell in range(ymin, ymax):
                        total += input_[k * rows + ell]
                output[i * rows + j] = total / ((xmax - xmin) * (ymax - ymin))


def _binary_array_to_hex(bits):
    bit_string = "".join(str(int(bit)) for bit in bits.flatten())
    width = int(math.ceil(len(bit_string) / 4))
    return f"{int(bit_string, 2):0{width}x}"


_HASHER = FINDHasher()


def hash_image(path: str) -> str:
    """Return the reference 64-character FINd hash for an image path.

    The function accepts any Pillow-readable image path that the supplied FINd
    reference algorithm can process, and returns a 256-bit hash encoded as
    64 lowercase hexadecimal characters.
    """
    return _HASHER.from_file(Path(path))
