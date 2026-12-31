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
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include "kv_client.h"
#include "nds_interface.h"
#include "slot_layout.h"

namespace UC::AsuStore::PyNds {
namespace {

using kv::CacheKey;
using kv::IoContext;
using kv::KVBuffer;
using kv::MemoryRegion;
using kv::QueryMode;
using kv::RegisteredMemory;
using kv::Status;
using kv::StatusCode;
using kv::TaskId;
using kv::TaskResult;

struct Keys {
    std::vector<std::uint64_t> low;
    std::vector<std::uint16_t> high;

    bool Append(const CacheKey& key)
    {
        const auto* digest = key.TryGetStringKey();
        if (!digest || digest->size() != 16) { return false; }
        // First ten digest bytes in a fixed little-endian encoding. libndskv
        // applies key_scatter consistently to lookup, read and write.
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(digest->data());
        std::uint64_t value = 0;
        for (int i = 0; i < 8; ++i) { value |= std::uint64_t(bytes[i]) << (8 * i); }
        low.push_back(value);
        high.push_back(bytes[8] | (bytes[9] << 8));
        return true;
    }
};

Status Invalid(const std::string& message)
{
    return Status::Error(StatusCode::INVALID_ARGUMENT, message);
}

Status Lookup(const Slot& slot, Keys& keys, QueryMode mode, TaskResult& result)
{
    const auto count = keys.low.size();
    kv::QueryResult query;
    if (mode == QueryMode::PREFIX) {
        const auto matched = NDS::isExists(std::move(keys.low), std::move(keys.high), slot.nsid);
        if (matched < 0 || static_cast<std::size_t>(matched) > count) {
            return Status::Error(StatusCode::IO_ERROR, "PyNDS prefix lookup failed");
        }
        query.matchedKeyCount = matched;
        query.exists.resize(count, 0);
        std::fill_n(query.exists.begin(), matched, 1);
    } else {
        const auto rc = NDS::isExistsBitmap(std::move(keys.low), std::move(keys.high), slot.nsid,
                                            query.exists);
        if (rc || query.exists.size() != count) {
            return Status::Error(StatusCode::IO_ERROR, "PyNDS bitmap lookup failed");
        }
        const auto& hits = query.exists;
        query.matchedKeyCount = mode == QueryMode::EXACT
                                    ? std::count(hits.begin(), hits.end(), 1)
                                    : std::find(hits.rbegin(), hits.rend(), 0) - hits.rbegin();
    }
    query.valueSizes.assign(count, slot.page);
    result.queryResult = std::move(query);
    return Status::OK();
}

// The SDK has no unregister API and rereads the original MRs on reconnect.
// Keep only the registration and its padding buffer independent of client lifetimes.
struct NdsRegistration {
    std::mutex mu;
    bool attempted{false};
    std::unordered_map<std::string, std::string> attrs;
    SlotLayout layout;
    std::vector<RegisteredMemory> handles;
    std::vector<std::uint8_t> scratch;
    std::uint8_t* padded{nullptr};

    Status Configure(const kv::KvClientConfig& config)
    {
        if (layout.slots.empty()) {
            const auto path = config.attrs.find("config_path");
            if (path == config.attrs.end()) { return Invalid("Missing pynds_config_path"); }
            SlotLayout parsed;
            auto status = parsed.Load(path->second, config);
            if (!status.ok()) { return status; }
            attrs = config.attrs;
            layout = std::move(parsed);
            return Status::OK();
        }
        if (attrs != config.attrs || layout.slots.size() != config.namespaceValueSizes.size()) {
            return Invalid("Incompatible process-wide PyNDS configuration");
        }
        for (const auto& [ns, slot] : layout.slots) {
            const auto it = config.namespaceValueSizes.find(ns);
            if (it == config.namespaceValueSizes.end() || it->second != slot.page) {
                return Invalid("Incompatible PyNDS page size for namespace " + ns);
            }
        }
        return Status::OK();
    }

    Status Register(const std::vector<MemoryRegion>& regions)
    {
        if (attempted) {
            if (regions.size() != handles.size()) {
                return Invalid("PyNDS cannot reinitialize, restart worker");
            }
            for (std::size_t i = 0; i < regions.size(); ++i) {
                const auto& r = handles[i].region;
                if (regions[i].addr != r.addr || regions[i].size != r.size ||
                    regions[i].memoryType != r.memoryType) {
                    return Invalid("PyNDS host regions changed, restart worker");
                }
            }
            return Status::OK();
        }

        std::vector<void*> addrs;
        std::vector<std::uint64_t> lengths;
        std::vector<RegisteredMemory> registered;
        std::uint64_t end = 0;
        for (const auto& r : regions) {
            if (r.memoryType != kv::MemoryType::HOST || !r.addr || r.addr % 4096 || !r.size ||
                r.addr < end || r.size > UINT64_MAX - r.addr) {
                return Invalid("Expected sorted disjoint page-aligned PyNDS host regions");
            }
            end = r.addr + r.size;
            addrs.push_back(reinterpret_cast<void*>(r.addr));
            lengths.push_back(r.size);
            registered.push_back({r, registered.size() + 1, 0});
        }
        const auto scratchBytes = layout.scratchBytes;
        if (scratchBytes) {
            scratch.resize(scratchBytes + 4095);
            void* ptr = scratch.data();
            auto space = scratch.size();
            padded = static_cast<std::uint8_t*>(std::align(4096, scratchBytes, ptr, space));
            addrs.push_back(padded);
            lengths.push_back(scratchBytes);
        }
        const auto agent = attrs.find("agent_path");
        const auto* agentPath = agent == attrs.end() ? nullptr : agent->second.c_str();
        attempted = true;
        if (NDS::initMulti(std::move(addrs), std::move(lengths), attrs.at("config_path").c_str(),
                           agentPath) != 0) {
            return Status::Error(StatusCode::IO_ERROR, "NDS::initMulti failed, restart worker");
        }
        handles = std::move(registered);
        return Status::OK();
    }
};

NdsRegistration registration;

// Keep queries on a separate lane so a large backup cannot block prefix discovery.
class PyNdsKvClient final : public kv::KvClient {
public:
    ~PyNdsKvClient() override
    {
        if (queryWorker_.joinable() || dataWorker_.joinable()) { Shutdown(); }
    }

    Status Init(const kv::KvClientConfig& config) override
    {
        std::scoped_lock lock(mu_, registration.mu);
        if (stopping_) { return Invalid("PyNDS is shut down"); }
        if (!config.maxInflightTasks) { return Invalid("Invalid PyNDS inflight limit"); }
        auto status = registration.Configure(config);
        if (!status.ok()) { return status; }
        if (maxInflight_) {
            if (config.defaultWaitTimeoutMs != waitTimeoutMs_ ||
                config.maxInflightTasks != maxInflight_) {
                return Invalid("Incompatible PyNDS client settings");
            }
            return Status::OK();
        }
        maxInflight_ = config.maxInflightTasks;
        waitTimeoutMs_ = config.defaultWaitTimeoutMs;
        return Status::OK();
    }

    Status RegisterRegions(const std::vector<MemoryRegion>& regions,
                           std::vector<RegisteredMemory>& registered) override
    {
        std::scoped_lock lock(mu_, registration.mu);
        if (!maxInflight_ || stopping_ || regions.empty()) {
            return Invalid("PyNDS requires a configured client and host regions");
        }
        auto status = registration.Register(regions);
        if (!status.ok()) { return status; }
        registered = registration.handles;
        if (ready_) { return Status::OK(); }
        try {
            queryWorker_ = std::thread([this] { Run(queries_); });
            dataWorker_ = std::thread([this] { Run(data_); });
        } catch (const std::system_error& e) {
            stopping_ = true;
            wake_.notify_all();
            return Status::Error(StatusCode::INTERNAL_ERROR, e.what());
        }
        ready_ = true;
        return Status::OK();
    }

    Status QueryAsync(std::string ns, const std::vector<CacheKey>& input, TaskId& id,
                      const IoContext& context, QueryMode mode) override
    {
        Keys keys;
        for (const auto& key : input) {
            if (!keys.Append(key)) { return Invalid("Expected a 16-byte HiCache key"); }
        }
        return Submit(ns, id, context, true,
                      [keys = std::move(keys), mode](const Slot& slot, TaskResult& result) mutable {
                          return Lookup(slot, keys, mode, result);
                      });
    }

    Status LoadAsync(std::string ns, const std::vector<KVBuffer>& entries, TaskId& id,
                     const IoContext& context) override
    {
        return Transfer(ns, entries, id, context, false);
    }

    Status StoreAsync(std::string ns, const std::vector<KVBuffer>& entries, TaskId& id,
                      const IoContext& context) override
    {
        return Transfer(ns, entries, id, context, true);
    }

    bool Check(TaskId id) override
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = tasks_.find(id);
        return it == tasks_.end() ||
               it->second.result.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready;
    }

    Status Wait(TaskId id, std::uint64_t timeout, TaskResult& result) override
    {
        Pending task;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = tasks_.find(id);
            if (it == tasks_.end()) {
                return Status::Error(StatusCode::TASK_NOT_FOUND, "Unknown PyNDS task");
            }
            task = std::move(it->second);
            tasks_.erase(it);
        }
        const auto ms = std::chrono::milliseconds(timeout ? timeout : waitTimeoutMs_);
        if (task.result.wait_for(ms) != std::future_status::ready) {
            // Only queries own all their inputs. A timed-out DMA must stop
            // touching SGLang pages before the caller is allowed to reuse them.
            if (!task.query) { task.result.wait(); }
            return Status::Error(StatusCode::TIMEOUT, "PyNDS wait timed out");
        }
        result = task.result.get();
        return Status::OK();
    }

    Status GetFinished(const std::vector<TaskId>& ids, std::vector<TaskResult>& results) override
    {
        results.clear();
        for (auto id : ids) {
            auto& result = results.emplace_back();
            if (!Check(id)) {
                result.status.code = StatusCode::IN_PROGRESS;
            } else if (auto status = Wait(id, 0, result); !status.ok()) {
                result.status = status;
            }
        }
        return Status::OK();
    }

    Status Shutdown() override
    {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopping_ = true;
        }
        wake_.notify_all();
        if (queryWorker_.joinable()) { queryWorker_.join(); }
        if (dataWorker_.joinable()) { dataWorker_.join(); }
        return Status::OK();
    }

    Status UnregisterRegions(const std::vector<RegisteredMemory>&) override
    {
        return Status::Error(StatusCode::UNSUPPORTED, "PyNDS registration is process-wide");
    }

    Status LoadAsyncWithConsistence(std::string, const std::vector<KVBuffer>&, TaskId&,
                                    const IoContext&) override
    {
        return Status::Error(StatusCode::UNSUPPORTED, "PyNDS consistent load unsupported");
    }

    Status DeleteAsync(std::string, const std::vector<CacheKey>&, TaskId&, const IoContext&) override
    {
        return Status::Error(StatusCode::UNSUPPORTED, "PyNDS delete unsupported");
    }

private:
    struct Pending {
        std::future<TaskResult> result;
        bool query;
    };
    using Job = std::packaged_task<TaskResult()>;
    using Queue = std::deque<Job>;

    void Run(Queue& queue)
    {
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mu_);
                wake_.wait(lock, [&] { return stopping_ || !queue.empty(); });
                if (queue.empty()) { return; }
                job = std::move(queue.front());
                queue.pop_front();
            }
            job();
        }
    }

    template <typename Operation>
    Status Submit(const std::string& ns, TaskId& id, const IoContext& context, bool query,
                  Operation op)
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!ready_ || stopping_) {
            return Status::Error(StatusCode::NOT_INITIALIZED, "PyNDS is not ready");
        }
        const auto& slots = registration.layout.slots;
        auto it = slots.find(ns);
        if (it == slots.end()) { return Invalid("Unknown PyNDS namespace"); }
        auto& queue = query ? queries_ : data_;
        if (tasks_.size() >= maxInflight_ || queue.size() >= maxInflight_) {
            return Status::Error(StatusCode::RESOURCE_BUSY, "PyNDS queue full");
        }
        Job job([slot = it->second, context, op = std::move(op)]() mutable {
            TaskResult result;
            try {
                if (context.prerequisite) { result.status = context.prerequisite(); }
                if (result.status.ok()) { result.status = op(slot, result); }
            } catch (const std::exception& e) {
                result.status = Status::Error(StatusCode::INTERNAL_ERROR, e.what());
            } catch (...) {
                result.status = Status::Error(StatusCode::INTERNAL_ERROR, "PyNDS worker exception");
            }
            return result;
        });
        id = ++last_;
        tasks_.emplace(id, Pending{job.get_future(), query});
        queue.push_back(std::move(job));
        wake_.notify_all();
        return Status::OK();
    }

    Status Transfer(const std::string& ns, const std::vector<KVBuffer>& entries, TaskId& id,
                    const IoContext& context, bool store)
    {
        return Submit(ns, id, context, false, [this, entries, store](const Slot& slot,
                                                                     TaskResult& result) {
            auto status = Batch(slot, entries, store);
            result.entryStatus.assign(entries.size(), status);
            return status;
        });
    }

    Status Batch(const Slot& slot, const std::vector<KVBuffer>& entries, bool store)
    {
        Keys keys;
        std::vector<std::uint8_t*> buffers;
        for (const auto& entry : entries) {
            const auto handle = entry.buffer.handle;
            const auto& r = entry.buffer.region;
            if (!handle || handle > registration.handles.size() ||
                r.memoryType != kv::MemoryType::HOST || entry.offset || r.size != slot.page ||
                !keys.Append(entry.key)) {
                return Invalid("Invalid PyNDS key, handle or page geometry");
            }
            const auto& mr = registration.handles[handle - 1].region;
            if (r.addr < mr.addr || r.size > mr.size || r.addr - mr.addr > mr.size - r.size) {
                return Invalid("PyNDS page outside registered memory");
            }
            buffers.push_back(reinterpret_cast<std::uint8_t*>(r.addr));
        }
        const auto io = store ? NDS::batchPut : NDS::batchGet;
        const auto count = buffers.size();
        if (!count) { return Status::OK(); }
        const auto failure = Status::Error(StatusCode::IO_ERROR, "PyNDS batch IO failed");
        if (slot.page == slot.bytes) {
            const auto rc = io(std::move(keys.low), std::move(keys.high), std::move(buffers),
                               std::vector<std::size_t>(count, 0),
                               std::vector<std::size_t>(count, slot.bytes),
                               std::vector<std::uint32_t>(count, slot.nsid));
            return rc == 0 ? Status::OK() : failure;
        }
        // A new client can attach while the last client's worker is still draining.
        std::lock_guard<std::mutex> lock(registration.mu);
        auto* padded = registration.padded;
        for (std::size_t i = 0; i < count; ++i) {
            if (store) {
                std::memcpy(padded, buffers[i], slot.page);
                std::memset(padded + slot.page, 0, slot.bytes - slot.page);
            }
            if (io({keys.low[i]}, {keys.high[i]}, {padded}, {0}, {slot.bytes}, {slot.nsid})) {
                return failure;
            }
            if (!store) { std::memcpy(buffers[i], padded, slot.page); }
        }
        return Status::OK();
    }

    std::uint32_t maxInflight_{0};
    std::uint64_t waitTimeoutMs_{0};
    std::mutex mu_;
    std::condition_variable wake_;
    bool ready_{false};
    bool stopping_{false};
    TaskId last_{0};
    std::unordered_map<TaskId, Pending> tasks_;
    Queue queries_;
    Queue data_;
    std::thread queryWorker_;
    std::thread dataWorker_;
};

}  // namespace
}  // namespace UC::AsuStore::PyNds

extern "C" kv::KvClient* CreatePyNdsKvClient() { return new UC::AsuStore::PyNds::PyNdsKvClient(); }
