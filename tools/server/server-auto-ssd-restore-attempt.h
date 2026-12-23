#pragma once

namespace server_auto_ssd {

// A full reprocess retires the attempt for this task, without changing the
// required-prefix validation state. Another task's attempt remains intact.
inline bool retire_restore_attempt(int task_id, int & owner, bool & retry, bool & committed) {
    if (task_id < 0 || owner != task_id) return false;
    owner = -1;
    retry = false;
    committed = false;
    return true;
}

} // namespace server_auto_ssd
