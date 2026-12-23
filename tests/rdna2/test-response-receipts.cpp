#include "server-agent-safety.h"

#include <iostream>
#include <stdexcept>

using namespace server_agent_safety;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        AgentLedger ledger;
        ledger.append_event("run-1", "run_start", 100, {{"task", "receipts"}});
        ledger.append_event("run-1", "step", 101, {{"index", 0}});

        response_receipt_identity identity;
        identity.binary_sha256  = "binary-hash";
        identity.model_sha256   = "model-hash";
        identity.settings_sha256 = "settings-hash";
        identity.prefix_sha256  = "prefix-hash";
        identity.cache_source   = "resident";
        identity.checkpoint_id  = "ckpt-0123456789abcdef";
        identity.otel_trace_id  = "0123456789abcdef0123456789abcdef";
        identity.otel_span_id   = "0123456789abcdef";

        const std::string secret = "receipt-secret";
        const std::string response = "the answer is 4";
        const auto receipt = ledger.sign_response_receipt("run-1", response, secret, identity);
        CHECK(receipt.run_id == "run-1");
        CHECK(receipt.seq_no == 2);
        CHECK(receipt.response_sha256.size() == 64);
        CHECK(receipt.signature_sha256.size() == 64);
        CHECK(receipt.binary_sha256 == identity.binary_sha256);
        CHECK(receipt.model_sha256 == identity.model_sha256);
        CHECK(receipt.settings_sha256 == identity.settings_sha256);
        CHECK(receipt.prefix_sha256 == identity.prefix_sha256);
        CHECK(receipt.cache_source == "resident");
        CHECK(receipt.checkpoint_id == "ckpt-0123456789abcdef");
        CHECK(receipt.otel_trace_id == identity.otel_trace_id);
        CHECK(receipt.otel_span_id == identity.otel_span_id);
        CHECK(AgentLedger::verify_response_receipt(receipt, response, secret));

        // Every identity field is covered by the signature: mutating any one
        // of them breaks verification.
        auto tampered = receipt;
        tampered.binary_sha256 = "other";
        CHECK(!AgentLedger::verify_response_receipt(tampered, response, secret));
        tampered = receipt;
        tampered.model_sha256 = "other";
        CHECK(!AgentLedger::verify_response_receipt(tampered, response, secret));
        tampered = receipt;
        tampered.settings_sha256 = "other";
        CHECK(!AgentLedger::verify_response_receipt(tampered, response, secret));
        tampered = receipt;
        tampered.prefix_sha256 = "other";
        CHECK(!AgentLedger::verify_response_receipt(tampered, response, secret));
        tampered = receipt;
        tampered.cache_source = "ssd";
        CHECK(!AgentLedger::verify_response_receipt(tampered, response, secret));
        tampered = receipt;
        tampered.checkpoint_id = "other";
        CHECK(!AgentLedger::verify_response_receipt(tampered, response, secret));
        tampered = receipt;
        tampered.otel_trace_id = "other";
        CHECK(!AgentLedger::verify_response_receipt(tampered, response, secret));
        tampered = receipt;
        tampered.otel_span_id = "other";
        CHECK(!AgentLedger::verify_response_receipt(tampered, response, secret));

        // Wrong response or secret fails.
        CHECK(!AgentLedger::verify_response_receipt(receipt, response + "!", secret));
        CHECK(!AgentLedger::verify_response_receipt(receipt, response, "wrong-secret"));

        // JSON round trip keeps every field and still verifies.
        signed_response_receipt decoded;
        std::string error;
        CHECK(signed_response_receipt::from_json(receipt.to_json(), decoded, error));
        CHECK(decoded.signature_sha256 == receipt.signature_sha256);
        CHECK(decoded.otel_span_id == receipt.otel_span_id);
        CHECK(AgentLedger::verify_response_receipt(decoded, response, secret));
        CHECK(!signed_response_receipt::from_json({{"run_id", "x"}}, decoded, error));

        // The original overload keeps its behavior (empty identity fields).
        const auto legacy = ledger.sign_response_receipt("run-1", response, secret);
        CHECK(legacy.binary_sha256.empty() && legacy.otel_trace_id.empty());
        CHECK(AgentLedger::verify_response_receipt(legacy, response, secret));

        std::cout << "PASS test-response-receipts checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-response-receipts checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
