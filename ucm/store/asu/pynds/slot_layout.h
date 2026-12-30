/**
 * MIT License
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 * */
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include "kv_types.h"

namespace UC::AsuStore::PyNds {

struct Slot {
    std::uint32_t nsid;
    std::size_t page;
    std::size_t bytes;
};

// Mirror libndskv's global last-write-wins and per-namespace overrides. A short
// read can overwrite the next host page, so never guess the slot size.
class SlotLayout {
public:
    kv::Status Load(const std::string& path, const kv::KvClientConfig& config)
    {
        const auto wrapper = path.substr(0, path.find_last_of("/\\") + 1) + "nds_wrapper.conf";
        std::ifstream file(wrapper);
        if (!file || path.size() >= 1000 || !std::ifstream(path)) {
            return Invalid("Cannot read PyNDS config and adjacent nds_wrapper.conf");
        }
        std::string line;
        while (std::getline(file, line)) {
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos || line[first] == '#') { continue; }
            char name[64]{};
            char value[128]{};
            if (line.size() >= 255 ||
                std::sscanf(line.c_str() + first, "%63[^=]=%127s", name, value) != 2) {
                return Invalid("Malformed nds_wrapper.conf");
            }
            std::string key(name);
            key.erase(key.find_last_not_of(" \t") + 1);
            if (!Parse(key, value)) { return Invalid("Invalid PyNDS option: " + key); }
        }
        if (file.bad() || config.namespaceValueSizes.empty()) {
            return Invalid("Missing PyNDS namespace geometry");
        }
        for (const auto& item : config.namespaceValueSizes) {
            const auto nsid = ParseNumber(item.first.c_str());
            if (!nsid || !item.second) { return Invalid("Invalid PyNDS namespace or page"); }
            const auto it = overrides_.find(nsid);
            const auto bytes = it == overrides_.end() ? global_ : it->second;
            if (bytes < item.second) {
                return Invalid("PyNDS nsid=" + item.first + " needs a slot >= " +
                               std::to_string(item.second) + " bytes, configured " +
                               std::to_string(bytes));
            }
            slots.emplace(item.first, Slot{nsid, item.second, bytes});
            if (bytes > item.second) { scratchBytes = std::max(scratchBytes, bytes); }
        }
        return kv::Status::OK();
    }

    std::unordered_map<std::string, Slot> slots;
    std::size_t scratchBytes{0};

private:
    static kv::Status Invalid(const std::string& message)
    {
        return kv::Status::Error(kv::StatusCode::INVALID_ARGUMENT, message);
    }

    static std::uint32_t ParseNumber(const char* text)
    {
        char* end = nullptr;
        const auto n = std::strtoull(text, &end, 10);
        if (*end || n > std::numeric_limits<std::uint32_t>::max()) { return 0; }
        return static_cast<std::uint32_t>(n);
    }

    bool Parse(const std::string& key, const char* value)
    {
        constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
        if (key == "value_size_mb") {
            char* end = nullptr;
            const double bytes = std::strtod(value, &end) * 1024 * 1024;
            if (*end || !std::isfinite(bytes) || bytes < 1 || bytes > limit) { return false; }
            global_ = static_cast<std::size_t>(bytes + 0.5);
            return true;
        }
        const std::string prefix = "value_size_kb_nsid";
        if (key != "value_size_kb" && key.compare(0, prefix.size(), prefix) != 0) { return true; }
        const auto bytes = static_cast<std::size_t>(ParseNumber(value)) * 1024;
        if (key == "value_size_kb") {
            global_ = bytes;
        } else {
            const auto nsid = ParseNumber(key.c_str() + prefix.size());
            if (!nsid) { return false; }
            overrides_[nsid] = bytes;
        }
        return bytes && bytes <= limit;
    }

    std::size_t global_{0};
    std::unordered_map<std::uint32_t, std::size_t> overrides_;
};

}  // namespace UC::AsuStore::PyNds
