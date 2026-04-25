#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <optional>

namespace oj {

// Generate a valid task set that satisfies all constraints.
auto generate_tasks(const Description &desc) -> std::vector<Task> {
    std::vector<Task> tasks;
    tasks.resize(desc.task_count);

    const auto kCPU = PublicInformation::kCPUCount;
    const auto kStart = PublicInformation::kStartUp;
    const auto kSave = PublicInformation::kSaving;
    const double cap = std::pow(static_cast<double>(kCPU), PublicInformation::kAccel);

    // Initialize with minimum per-task values
    time_t exec_min = desc.execution_time_single.min;
    time_t exec_max = desc.execution_time_single.max;
    priority_t prio_min = desc.priority_single.min;

    time_t sum_exec = exec_min * static_cast<time_t>(desc.task_count);

    for (task_id_t i = 0; i < desc.task_count; ++i) {
        tasks[i].launch_time = 0;
        tasks[i].execution_time = exec_min;
        tasks[i].priority = prio_min;
        // Set a safe initial deadline; will refine after adjusting exec time
        tasks[i].deadline = std::max(desc.deadline_time.min, static_cast<time_t>(kStart + kSave + 2));
    }

    // Ensure total execution time is within the required sum range
    if (sum_exec < desc.execution_time_sum.min) {
        time_t need = desc.execution_time_sum.min - sum_exec;
        for (task_id_t i = 0; i < desc.task_count && need > 0; ++i) {
            time_t can_add = exec_max - tasks[i].execution_time;
            time_t add = std::min(can_add, need);
            tasks[i].execution_time += add;
            need -= add;
        }
        sum_exec = 0;
        for (const auto &t : tasks) sum_exec += t.execution_time;
    }

    // Cap total execution time to not exceed maximum allowed sum (should already be satisfied by construction)
    if (sum_exec > desc.execution_time_sum.max) {
        time_t over = sum_exec - desc.execution_time_sum.max;
        for (task_id_t i = 0; i < desc.task_count && over > 0; ++i) {
            time_t can_dec = tasks[i].execution_time - exec_min;
            time_t dec = std::min(can_dec, over);
            tasks[i].execution_time -= dec;
            over -= dec;
        }
    }

    // Set generous deadlines to maximize schedulability
    for (auto &t : tasks) {
        // Ensure feasibility strictly: expr < deadline
        double expr = static_cast<double>(kStart + kSave) + static_cast<double>(t.execution_time) / cap;
        time_t min_deadline = static_cast<time_t>(std::floor(expr)) + 1;
        time_t desired = desc.deadline_time.max;
        if (desired <= min_deadline) desired = min_deadline + 1;
        if (desired < desc.deadline_time.min) desired = desc.deadline_time.min;
        if (desired > desc.deadline_time.max) desired = desc.deadline_time.max;
        t.deadline = desired;
        if (t.launch_time >= t.deadline && t.deadline + 1 <= desc.deadline_time.max) t.deadline += 1;
    }

    // Sort by launch_time as required by runtime
    std::ranges::sort(tasks, {}, &Task::launch_time);
    return tasks;
}

} // namespace oj

namespace oj {

// Greedy single-task scheduler using all CPUs.
auto schedule_tasks(time_t time, std::vector<Task> list, const Description & /*desc*/) -> std::vector<Policy> {
    static task_id_t next_task_id = 0;
    const task_id_t first_id = next_task_id;
    const task_id_t last_id = next_task_id + list.size();
    next_task_id += list.size();

    struct Info { double remaining; time_t deadline; priority_t prio; bool done; };
    struct Run { task_id_t id; time_t start; };
    struct Save { task_id_t id; time_t launch_start; time_t finish; };

    static std::vector<Info> info;
    static std::optional<Run> running;
    static std::optional<Save> saving;

    const auto kCPU = PublicInformation::kCPUCount;
    const double cap = std::pow(static_cast<double>(kCPU), PublicInformation::kAccel);
    const time_t kStart = PublicInformation::kStartUp;
    const time_t kSave = PublicInformation::kSaving;

    // Ensure info size
    if (info.size() < last_id) info.resize(last_id);

    // Register new tasks
    for (task_id_t i = 0; i < list.size(); ++i) {
        task_id_t tid = first_id + i;
        info[tid] = Info{static_cast<double>(list[i].execution_time), list[i].deadline, list[i].priority, false};
    }

    std::vector<Policy> ops;

    // If a saving just finished at this time, update remaining and clear saving state.
    if (saving && time == saving->finish) {
        auto tid = saving->id;
        // Only counts if finish time <= deadline
        if (saving->finish <= info[tid].deadline && !info[tid].done) {
            double duration = static_cast<double>(saving->finish - saving->launch_start);
            double eff = duration > kStart ? (duration - kStart) * cap : 0.0;
            if (eff > 0) {
                info[tid].remaining = std::max(0.0, info[tid].remaining - eff);
                if (info[tid].remaining <= 0.0) info[tid].done = true;
            }
        }
        saving.reset();
    }

    // If currently running, consider saving conditions
    if (running) {
        auto tid = running->id;
        time_t start = running->start;
        time_t duration = (time > start ? time - start : 0);

        bool must_cancel = (time + kSave > info[tid].deadline) && duration < kStart;
        if (must_cancel) {
            ops.emplace_back(Cancel{tid});
            running.reset();
        } else if (duration >= kStart) {
            double eff_time = static_cast<double>(duration - kStart);
            double progress = eff_time * cap;
            bool can_finish = progress + 1e-9 >= info[tid].remaining; // epsilon
            bool last_chance = (time + kSave >= info[tid].deadline);
            if (can_finish || last_chance) {
                ops.emplace_back(Saving{tid});
                saving = Save{tid, start, time + kSave};
                running.reset();
            }
        }

        // If still running and no save/cancel, do nothing this tick
        if (!ops.empty()) return ops;
    }

    // If not running and not saving, launch a new task if available
    if (!running && !saving) {
        // Pick earliest deadline among unfinished tasks
        task_id_t pick = static_cast<task_id_t>(-1);
        time_t best_dead = 0;
        for (task_id_t tid = 0; tid < info.size(); ++tid) {
            if (tid >= next_task_id) break; // only known tasks
            if (info[tid].done) continue;
            if (info[tid].remaining <= 0) continue;
            if (time + kStart + kSave >= info[tid].deadline) continue; // cannot even save anything meaningful
            if (pick == static_cast<task_id_t>(-1) || info[tid].deadline < best_dead) {
                pick = tid;
                best_dead = info[tid].deadline;
            }
        }
        if (pick != static_cast<task_id_t>(-1)) {
            ops.emplace_back(Launch{kCPU, pick});
            running = Run{pick, time};
        }
    }

    return ops;
}

} // namespace oj
