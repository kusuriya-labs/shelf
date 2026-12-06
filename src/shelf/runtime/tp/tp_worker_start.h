#pragma once

#include <shelf/core/status.h>
#include <future>
#include <system_error>
#include <thread>
#include <vector>

namespace shelf::runtime {

template<class Workers, class Enter, class Run>
Status start_tp_workers(Workers& workers, Enter enter, Run run) {
    std::vector<std::future<Status>> results;
    results.reserve(workers.size());
    for (std::size_t r = 0; r < workers.size(); ++r) {
        std::promise<Status> result;
        results.push_back(result.get_future());
        try {
            workers[r]->thread = std::thread([r, enter, run, result = std::move(result)]() mutable {
                auto scope = enter(r);
                result.set_value(scope.ok() ? Status::make_ok() : scope.status());
                if (scope.ok()) run(r);
            });
        } catch (const std::system_error& error) {
            results.pop_back();
            for (auto& ready : results) ready.wait();
            return Status::invalid_state(error.what(), __FILE__, __LINE__);
        }
    }
    auto first = Status::make_ok();
    for (auto& result : results) {
        auto st = result.get();
        if (!st.ok() && first.ok()) first = st;
    }
    return first;
}

}
