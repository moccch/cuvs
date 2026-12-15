/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

namespace cuvs::neighbors::multi::ivf_rabitq::detail {

/**
 * Token rows of one query block. The tokens of a query fill consecutive query blocks; the rows
 * of its last block past its last token are padding.
 */
inline constexpr int kQueryBlockTokens = 32;

}  // namespace cuvs::neighbors::multi::ivf_rabitq::detail
