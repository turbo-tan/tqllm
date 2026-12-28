// Flash-Next DFlash2/MTP drop policy (no CUDA).
#include "core/env_flags.hpp"
#include "models/qwen/qwen4exp/dflash_rules.hpp"
#include <cstdio>
#include <string>

using namespace tqllm::flashnext;

static int failures = 0;
static void check(bool ok, const std::string & what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

int main() {
    // Eligible full-resident single-slot Ampere+ text server drops MTP when env is unset or falsy.
    check(should_drop_mtp_for_dflash(true, true, false, 1, 256, 256, false, false, true,
                                     tqllm::parse_env_bool(nullptr, false)) &&
          should_drop_mtp_for_dflash(true, true, false, 1, 257, 256, false, false, true,
                                     tqllm::parse_env_bool(nullptr, false)),
          "unset TQFN_KEEP_MTP_WITH_DFLASH drops MTP");
    check(should_drop_mtp_for_dflash(true, true, false, 1, 256, 256, false, false, true,
                                     tqllm::parse_env_bool("0", false)) &&
          should_drop_mtp_for_dflash(true, true, false, 1, 256, 256, false, false, true,
                                     tqllm::parse_env_bool("", false)) &&
          should_drop_mtp_for_dflash(true, true, false, 1, 256, 256, false, false, true,
                                     tqllm::parse_env_bool("false", false)),
          "TQFN_KEEP_MTP_WITH_DFLASH=0/empty/false still drops MTP");
    check(!should_drop_mtp_for_dflash(true, true, false, 1, 256, 256, false, false, true,
                                      tqllm::parse_env_bool("1", false)) &&
          !should_drop_mtp_for_dflash(true, true, false, 1, 256, 256, false, false, true,
                                      tqllm::parse_env_bool("true", false)),
          "TQFN_KEEP_MTP_WITH_DFLASH=1/true keeps MTP");
    // Explicit manifest mtp= always keeps MTP loaded.
    check(!should_drop_mtp_for_dflash(true, true, true, 1, 256, 256, false, false, true, false),
          "explicit manifest mtp= keeps MTP");
    // Partial final bank residency keeps MTP even if an earlier pre-bank estimate was optimistic.
    check(!should_drop_mtp_for_dflash(true, true, false, 1, 255, 256, false, false, true, false) &&
          !should_drop_mtp_for_dflash(true, true, false, 1, 256, 0, false, false, true, false) &&
          !should_drop_mtp_for_dflash(true, true, false, 1, 256, -1, false, false, true, false),
          "partial final bank residency keeps MTP");
    // Preserved safety guards (mtp/dflash/multi-slot/volta/mmproj/mma).
    check(!should_drop_mtp_for_dflash(false, true, false, 1, 256, 256, false, false, true, false) &&
          !should_drop_mtp_for_dflash(true, false, false, 1, 256, 256, false, false, true, false) &&
          !should_drop_mtp_for_dflash(true, true, false, 0, 256, 256, false, false, true, false) &&
          !should_drop_mtp_for_dflash(true, true, false, 2, 256, 256, false, false, true, false) &&
          !should_drop_mtp_for_dflash(true, true, false, 1, 256, 256, true, false, true, false) &&
          !should_drop_mtp_for_dflash(true, true, false, 1, 256, 256, false, true, true, false) &&
          !should_drop_mtp_for_dflash(true, true, false, 1, 256, 256, false, false, false, false),
          "preserves mtp/dflash/multi-slot/volta/mmproj/mma guards");
    std::printf("dflash rules: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
