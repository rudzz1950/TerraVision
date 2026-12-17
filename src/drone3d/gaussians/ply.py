# Copyright (c) 2026 Anirudh Bharadwaj. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""The 17-float Gaussian PLY schema used by both fitting backends."""

import numpy as np

FIELDS = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()


def save(path, values):
    values = np.asarray(values, dtype="<f4")
    if (
        values.ndim != 2
        or values.shape[1] != len(FIELDS)
        or not len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid Gaussian parameters")
    with path.open("wb") as stream:
        stream.write(
            f"ply\nformat binary_little_endian 1.0\nelement vertex {len(values)}\n".encode()
        )
        for field in FIELDS:
            stream.write(f"property float {field}\n".encode())
        stream.write(b"end_header\n")
        values.tofile(stream)


def load(path):
    with path.open("rb") as stream:
        if (
            stream.readline().strip() != b"ply"
            or stream.readline().strip() != b"format binary_little_endian 1.0"
        ):
            raise ValueError("Expected binary little-endian PLY")
        line = stream.readline().split()
        if len(line) != 3 or line[:2] != [b"element", b"vertex"]:
            raise ValueError("Missing vertex count")
        count = int(line[2])
        for name in FIELDS:
            if stream.readline().strip() != f"property float {name}".encode():
                raise ValueError(f"Expected Gaussian field {name}")
        if (
            stream.readline().strip() != b"end_header"
            or count <= 0
            or path.stat().st_size - stream.tell() != count * len(FIELDS) * 4
        ):
            raise ValueError("Unexpected PLY payload length")
        result = np.fromfile(stream, dtype="<f4").reshape(count, len(FIELDS))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite Gaussian parameters")
    return result
