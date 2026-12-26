#pragma once
// File numbers 0, 1 and 2 are stdin, stdout and stderr. A library in the process may close one of them by mistake; the next
// file or connection opened then gets that number, and the next stray close cuts it off. So nothing of ours stays there:
//   hold_std_fds()    at the start: /dev/null on each of the three that is closed
//   off_std_fds(fd)   a new file or connection: moved to 3 or above, /dev/null left on the number it had
// Windows sockets and files are handles, not these numbers: nothing to do.
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace tqllm {
#ifdef _WIN32
inline void hold_std_fds() {}
inline int off_std_fds(int fd) { return fd; }
#else
inline void hold_std_fds() {
    int fd;
    do fd = ::open("/dev/null", O_RDWR); while (fd >= 0 && fd <= 2);  // open takes the lowest free number
    if (fd > 2) ::close(fd);
}
inline int off_std_fds(int fd) {
    if (fd < 0 || fd > 2) return fd;
    const int moved = ::fcntl(fd, F_DUPFD_CLOEXEC, 3);
    if (moved < 0) return fd;  // no free number: it still works where it is
    const int null = ::open("/dev/null", O_RDWR);
    if (null < 0) ::close(fd);
    else ::dup2(null, fd);  // in one step: no other thread can get the number in between
    if (null > 2) ::close(null);
    return moved;
}
#endif
}  // namespace tqllm
