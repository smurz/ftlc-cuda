#include "driver.h"
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef AF_ALG
#include <linux/if_alg.h>
#else
// Linux UAPI definitions absent from FTLC 0.4.26's socket headers.
#define AF_ALG 38
struct sockaddr_alg {
    uint16_t salg_family;
    uint8_t salg_type[14];
    uint32_t salg_feat, salg_mask;
    uint8_t salg_name[64];
};
#endif
#ifndef MSG_MORE
#define MSG_MORE 0x8000
#endif

enum { SHA_BYTES = 32, CHUNK_BYTES = 128 * 1024 };
static int context(void) {
    struct sockaddr_alg address = {.salg_family = AF_ALG, .salg_type = "hash", .salg_name = "sha256"};
    int parent = socket(AF_ALG, SOCK_SEQPACKET, 0);
    if (parent < 0) return -1;
    int fd = -1;
    if (!bind(parent, (struct sockaddr *)&address, sizeof address)) fd = accept(parent, NULL, NULL);
    close(parent);
    return fd;
}
static Str finish(int fd) {
    unsigned char hash[SHA_BYTES];
    ssize_t got = read(fd, hash, sizeof hash);
    close(fd);
    if (got != sizeof hash) return NULL;
    Str digits = "0123456789abcdef";
    char *hex = alloc_bytes(2 * SHA_BYTES + 1);
    for (size_t i = 0; i < sizeof hash; i++) {
        hex[2 * i] = digits[hash[i] >> 4];
        hex[2 * i + 1] = digits[hash[i] & 15];
    }
    return hex;
}
static Str kernel_digest(Str file) {
    int fd = context();
    if (fd < 0) return NULL;
    int input = open(file, O_RDONLY);
    if (input < 0) {
        close(fd);
        return NULL;
    }
    char block[CHUNK_BYTES];
    ssize_t count;
    while ((count = read(input, block, sizeof block)) > 0) {
        if (send(fd, block, count, MSG_MORE) != count) {
            count = -1;
            break;
        }
    }
    close(input);
    if (count < 0) {
        close(fd);
        return NULL;
    }
    return finish(fd);
}
Str digest(Str file, Str work) {
    // On WSL, the OpenSSL startup cost pays off for multi-megabyte tool images.
    enum { TOOL_BYTES = 1 << 20 };
    struct stat st;
    if (stat(file, &st) || st.st_size < TOOL_BYTES || access("/usr/bin/openssl", X_OK)) {
        Str hash = kernel_digest(file);
        if (hash) return hash;
    }
    Str result = fmt("%s/hash", work);
    Str argv[] = {"/usr/bin/openssl", "dgst", "-sha256", "-r", file, NULL};
    if (invoke(NULL, argv, result, NULL)) fail("SHA-256 failed for %s", file);
    Str text = read_text(result);
    if (strspn(text, "0123456789abcdef") != 2 * SHA_BYTES) fail("invalid SHA-256 output");
    return slice(text, 2 * SHA_BYTES);
}
Str checksum_text(Str text, Str work) {
    int fd = context();
    size_t n = strlen(text);
    if (fd >= 0) {
        if (send(fd, text, n, 0) == (ssize_t)n) {
            Str sum = finish(fd);
            if (sum) return sum;
        } else close(fd);
    }
    Str path = fmt("%s/identity", work);
    write_bytes(path, text, n);
    return digest(path, work);
}
