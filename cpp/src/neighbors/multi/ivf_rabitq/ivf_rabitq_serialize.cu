/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ivf_rabitq_serialize.cuh"

#include <cuvs/neighbors/multi/ivf_rabitq.hpp>
#include <cuvs/util/file_io.hpp>

#include <raft/core/error.hpp>

#include <istream>
#include <ostream>
#include <string>

namespace cuvs::neighbors::multi::ivf_rabitq {

void serialize(raft::resources const& res,
               const std::string& filename,
               const cuvs::neighbors::multi::ivf_rabitq::index& index)
{
  cuvs::util::kvikio_ofstream of(filename);
  detail::serialize(res, of, index);
  of.close();
  if (!of) { RAFT_FAIL("Error writing output %s", filename.c_str()); }
}

void serialize(raft::resources const& res,
               std::ostream& os,
               const cuvs::neighbors::multi::ivf_rabitq::index& index)
{
  detail::serialize(res, os, index);
}

void deserialize(raft::resources const& res,
                 const std::string& filename,
                 cuvs::neighbors::multi::ivf_rabitq::index* index)
{
  cuvs::util::kvikio_file_reader reader(filename);
  detail::deserialize(res, reader, index);
}

void deserialize(raft::resources const& res,
                 std::istream& is,
                 cuvs::neighbors::multi::ivf_rabitq::index* index)
{
  detail::deserialize(res, is, index);
}

}  // namespace cuvs::neighbors::multi::ivf_rabitq
