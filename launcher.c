#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char executable[PATH_MAX];
    ssize_t length = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    if (length < 0 || (size_t)length == sizeof(executable) - 1) {
        fputs("edge-voice: cannot resolve the release directory\n", stderr);
        return 1;
    }
    executable[length] = '\0';
    *strrchr(executable, '/') = '\0';
    if (chdir(executable) != 0 || chdir("..") != 0 ||
        setenv("PYTHONPATH", "vendor", 1) != 0 ||
        setenv("TMPDIR", "tmp", 1) != 0) {
        perror("edge-voice: initialize runtime");
        return 1;
    }

    char *arguments[argc + 10];
    const char *prefix[] = {"python3", "-B", "-S", "-X", "utf8", "edge_voice.py",
                            "--config", "config.yaml", "--dialog", "bin/edge-voice-dialog"};
    size_t next = sizeof(prefix) / sizeof(prefix[0]);
    for (size_t index = 0; index < next; ++index) {
        arguments[index] = (char *)prefix[index];
    }
    for (int index = 1; index < argc; ++index) {
        arguments[next++] = argv[index];
    }
    arguments[next] = NULL;
    execvp("python3", arguments);
    fprintf(stderr, "edge-voice: cannot run python3: %s\n", strerror(errno));
    return 1;
}
