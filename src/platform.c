#include "driver.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

bool exists(Str path) {
    struct stat st;
    return lstat(path, &st) == 0;
}
Str directory(Str path) {
    Str p = strrchr(path, '/');
    return p ? (p == path ? "/" : slice(path, p - path)) : ".";
}
void mkdirs(Str path) {
    if (exists(path)) return;
    Str parent = directory(path);
    if (!eq(parent, path)) mkdirs(parent);
    if (mkdir(path, 0700) && errno != EEXIST) fail("cannot create directory %s", path);
}
Str tempdir(Str parent) {
    if (!parent) parent = getenv("TMPDIR");
    if (!parent || !*parent) parent = "/tmp";
    char *name = (char *)fmt("%s/ftlc-cuda-XXXXXX", parent);
    if (!mkdtemp(name)) fail("cannot stage in %s", parent);
    char path[PATH_MAX];
    if (!realpath(name, path)) fail("cannot resolve work directory");
    return slice(path, strlen(path));
}
// Called only for private mkdtemp directories. Never traverse a symbolic link.
void remove_tree(Str dir) {
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (eq(e->d_name, ".") || eq(e->d_name, "..")) continue;
        Str path = fmt("%s/%s", dir, e->d_name);
        struct stat st;
        if (!lstat(path, &st) && S_ISDIR(st.st_mode)) remove_tree(path);
        else unlink(path);
    }
    closedir(d);
    rmdir(dir);
}
Str executable(Str path) {
    List dirs = split(getenv("PATH") ? getenv("PATH") : "", ":");
    EACH(i, dirs) {
        Str candidate = strchr(path, '/') || !*dirs.v[i] ? path : fmt("%s/%s", dirs.v[i], path);
        char full[PATH_MAX];
        if (!access(candidate, X_OK) && realpath(candidate, full)) return slice(full, strlen(full));
        if (strchr(path, '/')) break;
    }
    fail("cannot find executable %s", path);
}
static bool transfer(Str src, int dst) {
    int fd = open(src, O_RDONLY);
    if (fd < 0) return false;
    // One transfer buffer per copy avoids staging an entire binary in process memory.
    char buf[64 * 1024];
    bool ok = true;
    while (ok) {
        ssize_t n = read(fd, buf, sizeof buf);
        if (n <= 0) {
            ok = n == 0;
            break;
        }
        for (ssize_t done = 0; done < n;) {
            ssize_t written = write(dst, buf + done, n - done);
            if (written <= 0) {
                ok = false;
                break;
            }
            done += written;
        }
    }
    close(fd);
    return ok;
}
void copy_file(Str src, Str dest) {
    int fd = open(dest, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) fail("cannot open %s", dest);
    bool ok = transfer(src, fd);
    if (close(fd) || !ok) fail("cannot copy %s", src);
}
void publish(Str from, Str to) {
    char *tmp = (char *)fmt("%s/.ftlc-XXXXXX", directory(to));
    int fd = mkstemp(tmp);
    if (fd < 0) fail("cannot create temporary output for %s", to);
    bool ok = transfer(from, fd);
    if (close(fd) || !ok || rename(tmp, to)) {
        unlink(tmp);
        fail("cannot publish %s", to);
    }
}
static void redirect(Str path, int target) {
    if (!path) return;
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || dup2(fd, target) < 0) _exit(126);
    if (fd != target) close(fd);
}
int invoke(Str dir, Str *cmd, Str output, Str errors) {
    fflush(NULL);
    pid_t pid = fork();
    if (pid < 0) fail("cannot launch %s", cmd[0]);
    if (!pid) {
        if (dir && chdir(dir)) _exit(126);
        redirect(output, STDOUT_FILENO);
        if (output && errors && eq(output, errors)) {
            if (dup2(STDOUT_FILENO, STDERR_FILENO) < 0) _exit(126);
        } else redirect(errors, STDERR_FILENO);
        execvp(cmd[0], (char *const *)cmd);
        _exit(127);
    }
    int status;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) fail("wait failed");
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
Str stage(Options *o, Str root) {
    Str tool = fmt("%s/ftlc", root);
    if (access(o->ftlc, R_OK) && !strchr(o->ftlc, '/')) o->ftlc = executable(o->ftlc);
    copy_file(o->ftlc, tool);
    if (!eq(digest(tool, root), FTLC_DIGEST)) fail("expected the FTLC 0.4.26 Linux x64 release");
    if (chmod(tool, 0500)) fail("cannot execute private FTLC image");
    return tool;
}
