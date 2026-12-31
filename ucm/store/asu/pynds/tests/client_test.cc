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
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include "kv_client.h"
#include "nds_interface.h"

extern "C" kv::KvClient* CreatePyNdsKvClient();

namespace {
using Key = std::tuple<std::uint32_t, std::uint64_t, std::uint16_t>;
std::map<Key, std::vector<std::uint8_t>> objects;
alignas(4096) std::array<std::uint8_t, 8192> host;
int registrations = 0;
int prefixCalls = 0;
int bitmapCalls = 0;
bool failQuery = false;
bool failIo = false;

void Require(bool ok, const char* message)
{
    if (!ok) { throw std::runtime_error(message); }
}

kv::CacheKey Digest(char high)
{
    std::string key(16, 'a');
    key[8] = high;
    return kv::CacheKey::FromString(key);
}

kv::KVBuffer Page(char high, std::size_t offset, std::size_t bytes)
{
    kv::KVBuffer entry;
    entry.key = Digest(high);
    entry.buffer.handle = offset / 4096 + 1;
    entry.buffer.region.addr = reinterpret_cast<std::uintptr_t>(host.data() + offset);
    entry.buffer.region.size = bytes;
    return entry;
}

}  // namespace

namespace NDS {
int32_t initMulti(std::vector<void*> addrs, std::vector<uint64_t> sizes, const char*,
                  const char* agent)
{
    ++registrations;
    return addrs.size() == 3 && addrs[0] == host.data() && addrs[1] == host.data() + 4096 &&
                   reinterpret_cast<std::uintptr_t>(addrs[2]) % 4096 == 0 &&
                   sizes == std::vector<uint64_t>{4096, 4096, 2048} &&
                   agent && std::string(agent) == "agent.conf"
               ? 0
               : -1;
}

int32_t isExists(std::vector<uint64_t> low, std::vector<uint16_t> high, uint32_t nsid)
{
    ++prefixCalls;
    if (failQuery) { return -1; }
    std::size_t i = 0;
    while (i < low.size() && objects.count({nsid, low[i], high[i]})) { ++i; }
    return static_cast<int32_t>(i);
}

int32_t isExistsBitmap(std::vector<uint64_t> low, std::vector<uint16_t> high, uint32_t nsid,
                       std::vector<uint8_t>& hits)
{
    ++bitmapCalls;
    if (failQuery) { return -1; }
    for (std::size_t i = 0; i < low.size(); ++i) {
        hits.push_back(objects.count({nsid, low[i], high[i]}));
    }
    return 0;
}

int32_t batchPut(std::vector<uint64_t> low, std::vector<uint16_t> high, std::vector<uint8_t*> ptr,
                 std::vector<size_t> offsets, std::vector<size_t> sizes, std::vector<uint32_t> nsids)
{
    if (failIo) { return 1; }
    for (std::size_t i = 0; i < low.size(); ++i) {
        if (offsets[i] || sizes[i] != (nsids[i] == 1 ? 4096u : 2048u)) { return -1; }
        if (nsids[i] == 1 && ptr[i] != host.data() + i * 4096) { return -1; }
        objects[{nsids[i], low[i], high[i]}].assign(ptr[i], ptr[i] + sizes[i]);
    }
    return 0;
}

int32_t batchGet(std::vector<uint64_t> low, std::vector<uint16_t> high, std::vector<uint8_t*> ptr,
                 std::vector<size_t> offsets, std::vector<size_t> sizes, std::vector<uint32_t> nsids)
{
    for (std::size_t i = 0; i < low.size(); ++i) {
        const auto& bytes = objects.at({nsids[i], low[i], high[i]});
        if (offsets[i] || bytes.size() != sizes[i]) { return -1; }
        std::memcpy(ptr[i], bytes.data(), sizes[i]);
    }
    return 0;
}
}  // namespace NDS

int main()
{
    std::unique_ptr<kv::KvClient> owner(CreatePyNdsKvClient());
    auto& client = *owner;
    auto Finish = [&client](kv::TaskId id) {
        kv::TaskResult result;
        Require(client.Wait(id, 5000, result).ok(), "wait");
        return result;
    };
    kv::KvClientConfig config;
    config.attrs = {{"config_path", "mock/nds_config.conf"}, {"agent_path", "agent.conf"}};
    config.namespaceValueSizes = {{"1", 4096}, {"2", 1500}};
    std::filesystem::create_directories("mock");
    std::ofstream("mock/nds_config.conf") << "# test\n";
    std::ofstream("mock/nds_wrapper.conf") << "read_batch_size_kb=128\nwrite_batch_size_kb=128\n"
                                             "value_size_kb=4\nvalue_size_kb_nsid2=2\n";
    auto bad = config;
    bad.namespaceValueSizes["2"] = 2050;
    Require(!client.Init(bad).ok(), "oversize page accepted");
    Require(client.Init(config).ok(), "allow slots smaller than the wrapper batch size");
    std::vector<kv::MemoryRegion> regions{
        Page('a', 0, 4096).buffer.region, Page('b', 4096, 4096).buffer.region};
    std::vector<kv::RegisteredMemory> handles;
    Require(client.RegisterRegions(regions, handles).ok(), "register");
    Require(client.Init(config).ok() && client.RegisterRegions(regions, handles).ok() &&
                handles.size() == 2 && registrations == 1,
            "expected one initMulti across both stores");
    auto changed = config;
    changed.namespaceValueSizes["2"] = 1400;
    Require(!client.Init(changed).ok(), "changed namespace geometry accepted on reuse");
    regions.pop_back();
    Require(!client.RegisterRegions(regions, handles).ok(), "changed MR accepted");

    kv::TaskId id{};
    const std::vector<kv::KVBuffer> pages{Page('a', 0, 4096), Page('b', 4096, 4096)};
    host.fill(9);
    host[4096] = 7;
    Require(client.StoreAsync("1", pages, id).ok() && Finish(id).status.ok(), "direct put");
    host.fill(0);
    Require(client.LoadAsync("1", pages, id).ok() && Finish(id).status.ok(), "direct get");
    Require(host[0] == 9 && host[4096] == 7 && objects.size() == 2, "80-bit key collision");

    const std::vector<kv::CacheKey> keys{Digest('a'), Digest('c'), Digest('b')};
    Require(client.QueryAsync("1", keys, id).ok(), "prefix");
    auto query = Finish(id).queryResult.value();
    Require(prefixCalls == 1 && bitmapCalls == 0, "prefix must use isExists");
    Require(query.matchedKeyCount == 1 && query.exists == std::vector<uint8_t>{1, 0, 0},
            "prefix stops at first miss");
    Require(client.QueryAsync("1", keys, id, {}, kv::QueryMode::EXACT).ok(), "bitmap");
    query = Finish(id).queryResult.value();
    Require(prefixCalls == 1 && bitmapCalls == 1, "exact must use isExistsBitmap");
    Require(query.matchedKeyCount == 2 && query.exists == std::vector<uint8_t>{1, 0, 1},
            "sparse bitmap");
    failQuery = true;
    Require(client.QueryAsync("1", keys, id).ok() && !Finish(id).status.ok(), "query error");
    Require(client.QueryAsync("1", keys, id, {}, kv::QueryMode::EXACT).ok() &&
                !Finish(id).status.ok(), "bitmap error");
    failQuery = false;

    const auto shortPage = Page('a', 2596, 1500);
    Require(client.StoreAsync("2", {shortPage}, id).ok() && Finish(id).status.ok(), "padded put");
    const auto& padded = objects.rbegin()->second;
    Require(padded[1499] == 9 && padded[1500] == 0 && padded.back() == 0, "padding leak");
    host.fill(3);
    Require(client.LoadAsync("2", {shortPage}, id).ok() && Finish(id).status.ok(), "padded get");
    Require(host[2595] == 3 && host[2596] == 9 && host[4095] == 9 && host[4096] == 3,
            "neighbor page overwritten");
    Require(client.LoadAsync("2", {Page('a', 2597, 1500)}, id).ok() && !Finish(id).status.ok(),
            "cross-region read accepted");
    failIo = true;
    Require(client.StoreAsync("1", pages, id).ok() && !Finish(id).status.ok(), "batch error");
    failIo = false;

    std::promise<void> gate;
    kv::IoContext context;
    context.prerequisite = [&gate] {
        gate.get_future().wait();
        return kv::Status::Error(kv::StatusCode::IO_ERROR, "stop");
    };
    Require(client.StoreAsync("1", pages, id, context).ok() && !client.Check(id), "async");
    std::vector<kv::TaskResult> results;
    Require(client.GetFinished({id}, results).ok() &&
                results.at(0).status.code == kv::StatusCode::IN_PROGRESS,
            "poll consumed unfinished task");
    gate.set_value();
    Require(!Finish(id).status.ok(), "prerequisite ignored");
    Require(client.Check(id) && client.Wait(id, 0, results[0]).code == kv::StatusCode::TASK_NOT_FOUND,
            "task consumed twice");
    Require(client.Shutdown().ok(), "shutdown");
    owner.reset();

    std::unique_ptr<kv::KvClient> next(CreatePyNdsKvClient());
    Require(!next->Init(changed).ok(), "changed page size accepted on reattach");
    Require(next->Init(config).ok(), "new client");
    Require(!next->RegisterRegions(regions, handles).ok(), "changed MR accepted on reattach");
    regions.push_back(Page('b', 4096, 4096).buffer.region);
    Require(next->RegisterRegions(regions, handles).ok() && registrations == 1,
            "reattach must reuse the SDK registration");
    host.fill(0);
    kv::TaskResult result;
    Require(next->LoadAsync("2", {shortPage}, id).ok() && next->Wait(id, 5000, result).ok() &&
                result.status.ok() && host[2596] == 9 && host[4095] == 9,
            "padded read after reattach");
    std::cout << "PyNDS client roundtrip passed\n";
    return 0;
}
