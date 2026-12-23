// Deterministic trusted-callback fixtures, not a real model recall benchmark.
#include "server-memory-intelligence.h"
#include "hash/hash.h"
#include "sqlite3.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace fs = std::filesystem;
using namespace server_memory_intel;
using json = nlohmann::json;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while(false)
static std::string digest(const std::string & bytes) { return hash_sha256_hex(bytes.data(), bytes.size()); }
struct sql_connection {
    sqlite3 * db = nullptr;
    explicit sql_connection(const fs::path & file) { CHECK(sqlite3_open(file.u8string().c_str(), &db) == SQLITE_OK); }
    ~sql_connection() { if (db) sqlite3_close(db); }
    void exec(const std::string & text) {
        char * error = nullptr;
        const int rc = sqlite3_exec(db, text.c_str(), nullptr, nullptr, &error);
        const std::string reason = error ? error : "";
        sqlite3_free(error);
        if (rc != SQLITE_OK) throw std::runtime_error(reason);
    }
    json scalar(const std::string & text) {
        sqlite3_stmt * statement = nullptr;
        CHECK(sqlite3_prepare_v2(db, text.c_str(), -1, &statement, nullptr) == SQLITE_OK);
        CHECK(sqlite3_step(statement) == SQLITE_ROW);
        json value;
        switch (sqlite3_column_type(statement,0)) {
            case SQLITE_INTEGER: value = sqlite3_column_int64(statement,0); break;
            case SQLITE_FLOAT: value = sqlite3_column_double(statement,0); break;
            case SQLITE_NULL: value = nullptr; break;
            default: value = std::string(reinterpret_cast<const char *>(sqlite3_column_text(statement,0))); break;
        }
        sqlite3_finalize(statement);
        return value;
    }
};
static self_quiz_answer verified(const self_quiz_request & request) {
    self_quiz_answer out;
    out.available = true;
    out.answer = request.fact.object_value;
    out.caveat = request.fact.caveat;
    out.source_id = request.fact.source_id;
    out.evidence = "Fixture source value: " + request.fact.object_value +
        (request.fact.caveat.empty() ? "" : "\n"+request.fact.caveat);
    out.evidence_sha256 = out.source_sha256 = digest(out.evidence);
    out.evidence_verified = true; // trusted synthetic fixture adapter only
    return out;
}
int main(int argc, char ** argv) {
    try {
        if (argc != 2) throw std::runtime_error("provide private D: fixture base");
        const auto base = fs::absolute(fs::u8path(argv[1]));
#if defined(_WIN32)
        CHECK(base.root_name() == L"D:");
#endif
        const auto root = base / ("rdna2-self-quiz-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        const auto path = root / "memory.sqlite";
        memory_intelligence_store store;
        std::string error;
        CHECK(store.open(path.u8string(), &error));
        sql_connection sql(path);
        const auto add = [&](const std::string & name, const std::string & expected, const std::string & caveat = "") {
            const memory_scope scope{"fixture-profile",name,"main"};
            const auto id = store.upsert_fact_with_metadata(scope,fact_kind::fact,"fixture", "description",expected,
                1.0,"fixture-source-"+name,1,1,false,fact_provenance::tool_observed,caveat,0.8,"",false,&error);
            CHECK(id > 0 && error.empty());
            return std::make_pair(scope,id);
        };
        const auto quality = [&](int64_t id) { return sql.scalar("SELECT quality FROM facts WHERE id="+std::to_string(id)).get<double>(); };
        const auto attempts = [&](int64_t id) { return sql.scalar("SELECT COALESCE(SUM(attempts),0) FROM self_quiz_items WHERE fact_id="+std::to_string(id)).get<int64_t>(); };
        const auto unchanged = [&](const self_quiz_report & report, int64_t id) {
            CHECK(report.asked == 0 && report.failed == 0 && report.quality_updates == 0);
            CHECK(std::abs(quality(id)-0.8) < 1e-9 && attempts(id) == 0);
        };
        auto initial = add("unavailable","948271");
        auto report = store.run_self_quiz_verified(initial.first,10,1,{}, {},&error);
        CHECK(report.unavailable == 1 && report.attempted == 0 && error.empty()); unchanged(report,initial.second);
        report = store.run_self_quiz_verified(initial.first,10,1,[](const self_quiz_request &) {
            self_quiz_answer a; a.failure_reason="CPU_helper_unavailable"; return a;
        },{},&error);
        CHECK(report.unavailable==1 && report.outcomes[0].reason=="CPU_helper_unavailable"); unchanged(report,initial.second);
        report = store.run_self_quiz_verified(initial.first,11,1,[](const self_quiz_request &) -> self_quiz_answer { throw std::runtime_error("offline"); },{},&error);
        CHECK(report.unavailable == 1 && report.attempted == 1 && error.empty()); unchanged(report,initial.second);
        report = store.run_self_quiz_verified(initial.first,12,1,[](const self_quiz_request & r) { auto a=verified(r); a.answer=" \n"; return a; },{},&error);
        CHECK(report.unavailable == 1); unchanged(report,initial.second);
        for (int mode=0; mode<5; ++mode) {
            report = store.run_self_quiz_verified(initial.first,20+mode,1,[&](const self_quiz_request & r) {
                auto a=verified(r);
                if (mode==0) a.evidence_verified=false;
                if (mode==1) a.source_id="another-source";
                if (mode==2) a.evidence_sha256=std::string(64,'0');
                if (mode==3) { a.evidence="9482710"; a.evidence_sha256=digest(a.evidence); }
                if (mode==4) a.source_sha256="missing";
                return a;
            },{},&error);
            CHECK(report.unavailable == 1 && error.empty()); unchanged(report,initial.second);
        }
        auto exact = add("exact","948271","only on Windows");
        report = store.run_self_quiz_verified(exact.first,30,1,[&](const self_quiz_request & r) {
            // Reentry reads are safe while answering.
            const auto history=store.get_fact_history(r.fact.scope,r.fact.subject,r.fact.predicate,&error);
            CHECK(history.size()==1 && error.empty());
            store.get_fact_sources(r.fact.scope,r.fact.id,&error);
            CHECK(error.empty());
            return verified(r);
        },{},&error);
        CHECK(report.asked==1 && report.correct==1 && report.quality_updates==1 && report.outcomes[0].verified_evidence);
        CHECK(std::abs(quality(exact.second)-0.86)<1e-9 && attempts(exact.second)==1);
        const auto stored = json::parse(sql.scalar("SELECT last_answer FROM self_quiz_items WHERE fact_id="+std::to_string(exact.second)).get<std::string>());
        CHECK(stored.at("verified_evidence")==true && stored.at("source_id")=="fixture-source-exact" && stored.at("evidence_sha256").get<std::string>().size()==64);
        store.close(); CHECK(store.open(path.u8string(),&error));
        report=store.run_self_quiz_verified(exact.first,31,1,verified,{},&error);
        CHECK(report.correct==1 && error.empty() && attempts(exact.second)==2);
        auto missing_caveat=add("missing-caveat-evidence","vim","only on Windows");
        report=store.run_self_quiz_verified(missing_caveat.first,40,1,[](const self_quiz_request & r) {
            auto a=verified(r); a.evidence="vim"; a.evidence_sha256=digest(a.evidence); return a;
        },{},&error);
        CHECK(report.unavailable==1); unchanged(report,missing_caveat.second);
        auto wrong_caveat=add("wrong-caveat-answer","vim","only on Windows");
        report=store.run_self_quiz_verified(wrong_caveat.first,41,1,[](const self_quiz_request & r) {
            auto a=verified(r); a.caveat="only on Linux"; a.allow_semantic=true; return a;
        },[](const std::string &) { return std::vector<float>{1,0}; },&error);
        CHECK(report.failed==1 && report.unavailable==0 && std::abs(quality(wrong_caveat.second)-0.56)<1e-9);
        for (const auto & expected : {std::string("948271"),std::string("MODEL-RD42")}) {
            auto item=add("changed-"+expected,expected);
            size_t embeds=0;
            report=store.run_self_quiz_verified(item.first,50,1,[](const self_quiz_request & r) {
                auto a=verified(r); a.answer+="0"; a.allow_semantic=true; return a;
            },[&](const std::string &) { ++embeds; return std::vector<float>{1,0}; },&error);
            CHECK(report.failed==1 && report.correct==0 && embeds==0);
            CHECK(std::abs(quality(item.second)-0.56)<1e-9);
        }
        auto spelled=add("spelled-quantity","there are eleven active groups");
        size_t quantity_embeds=0;
        report=store.run_self_quiz_verified(spelled.first,51,1,[](const self_quiz_request & r) {
            auto a=verified(r); a.answer="there are twelve active groups"; a.allow_semantic=true; return a;
        },[&](const std::string &) { ++quantity_embeds; return std::vector<float>{1,0}; },&error);
        CHECK(report.failed==1 && quantity_embeds==0 && std::abs(quality(spelled.second)-0.56)<1e-9);
        auto prose=add("prose","a calm green garden near home");
        const auto paraphrase=[](const self_quiz_request & r) { auto a=verified(r); a.answer="a peaceful leafy garden beside home"; a.allow_semantic=true; return a; };
        report=store.run_self_quiz_verified(prose.first,60,1,paraphrase,[&](const std::string &) {
            CHECK(!store.get_fact_history(prose.first,"fixture","description",&error).empty());
            return std::vector<float>{1,0};
        },&error);
        CHECK(report.correct==1 && report.quality_updates==1 && std::abs(quality(prose.second)-0.86)<1e-9);
        for (int mode=0; mode<4; ++mode) {
            const double before=quality(prose.second);
            report=store.run_self_quiz_verified(prose.first,61+mode,1,paraphrase,[&](const std::string &) -> std::vector<float> {
                if (mode==0) return {};
                if (mode==1) throw std::runtime_error("encoder unavailable");
                if (mode==2) return {std::numeric_limits<float>::quiet_NaN(),0};
                return {0,0};
            },&error);
            CHECK(report.unavailable==1 && report.failed==0 && report.asked==0 && quality(prose.second)==before && attempts(prose.second)==1);
        }
        auto legacy=add("legacy","strong value");
        report=store.run_self_quiz(legacy.first,70,1,[](const std::string &) { return "strong value"; },{},&error);
        CHECK(report.correct==1 && report.unverified==1 && report.quality_updates==0 && quality(legacy.second)==0.8);
        report=store.run_self_quiz(legacy.first,71,1,[](const std::string &) { return "wrong"; },{},&error);
        CHECK(report.failed==1 && report.unverified==1 && quality(legacy.second)==0.8);
        auto legacy_caveat=add("legacy-caveat","vim","only on Windows");
        size_t calls=0;
        report=store.run_self_quiz(legacy_caveat.first,72,1,[&](const std::string &) { ++calls; return "vim"; },{},&error);
        CHECK(report.unavailable==1 && calls==0); unchanged(report,legacy_caveat.second);
        auto changed=add("concurrent-fact","old value");
        int64_t replacement=0;
        report=store.run_self_quiz_verified(changed.first,80,1,[&](const self_quiz_request & r) {
            std::string worker_error;
            std::thread writer([&] { replacement=store.upsert_fact_with_metadata(changed.first,fact_kind::fact,"fixture","description",
                "new value",1.0,"replacement-source",2,2,false,fact_provenance::tool_observed,"",0.9,"",false,&worker_error); });
            writer.join(); CHECK(replacement>0 && worker_error.empty());
            return verified(r);
        },{},&error);
        CHECK(report.stale==1 && report.asked==0 && report.failed==0 && quality(changed.second)==0.8 && quality(replacement)==0.9 && attempts(changed.second)==0);
        auto changed_quiz=add("concurrent-quiz","same value");
        report=store.run_self_quiz_verified(changed_quiz.first,90,1,[&](const self_quiz_request & r) {
            const auto inner=store.run_self_quiz(changed_quiz.first,91,1,[](const std::string &) { return "same value"; },{},&error);
            CHECK(inner.unverified==1 && inner.correct==1);
            return verified(r);
        },{},&error);
        CHECK(report.stale==1 && report.asked==0 && quality(changed_quiz.second)==0.8 && attempts(changed_quiz.second)==1);
        auto access_changed=add("changed-access","same value");
        report=store.run_self_quiz_verified(access_changed.first,95,1,[&](const self_quiz_request & r) {
            sql.exec("UPDATE facts SET access_count=access_count+1 WHERE id="+std::to_string(r.fact.id));
            return verified(r);
        },{},&error);
        CHECK(report.stale==1 && report.asked==0 && quality(access_changed.second)==0.8 && attempts(access_changed.second)==0);
        auto close_item=add("changed-store","same value");
        report=store.run_self_quiz_verified(close_item.first,100,1,[&](const self_quiz_request & r) {
            store.close(); CHECK(store.open((root/"other.sqlite").u8string(),&error)); return verified(r);
        },{},&error);
        CHECK(report.stale==1 && report.asked==0 && quality(close_item.second)==0.8 && attempts(close_item.second)==0);
        store.close(); CHECK(store.open(path.u8string(),&error));
        auto atomic=add("atomic-rollback","exact value");
        sql.exec("CREATE TRIGGER refuse_quality BEFORE UPDATE OF quality ON facts WHEN OLD.id="+std::to_string(atomic.second)+" BEGIN SELECT RAISE(ABORT,'fixture quality refusal'); END;");
        report=store.run_self_quiz_verified(atomic.first,110,1,verified,{},&error);
        CHECK(!error.empty() && report.asked==0 && quality(atomic.second)==0.8 && attempts(atomic.second)==0);
        CHECK(sql.scalar("SELECT COUNT(*) FROM self_quiz_items WHERE fact_id="+std::to_string(atomic.second))==0);
        auto damaged_during=add("quiz-damaged-during-callback","exact value");
        store.run_self_quiz(damaged_during.first,115,1,[](const std::string &) { return "exact value"; },{},&error);
        report=store.run_self_quiz_verified(damaged_during.first,116,1,[&](const self_quiz_request & r) {
            sql.exec("UPDATE self_quiz_items SET last_answer='tampered' WHERE fact_id="+std::to_string(r.fact.id));
            return verified(r);
        },{},&error);
        CHECK(report.corrupt==1 && report.asked==0 && !error.empty() && quality(damaged_during.second)==0.8 && attempts(damaged_during.second)==1);
        auto corrupt=add("corrupt-quiz","exact value");
        store.run_self_quiz(corrupt.first,120,1,[](const std::string &) { return "exact value"; },{},&error);
        sql.exec("UPDATE self_quiz_items SET attempts=999 WHERE fact_id="+std::to_string(corrupt.second));
        calls=0;
        report=store.run_self_quiz_verified(corrupt.first,121,1,[&](const self_quiz_request & r) { ++calls; return verified(r); },{},&error);
        CHECK(report.corrupt==1 && report.asked==0 && calls==0 && !error.empty() && quality(corrupt.second)==0.8 && attempts(corrupt.second)==999);
        auto corrupt_fact=add("corrupt-fact","exact value");
        sql.exec("UPDATE facts SET object_value='tampered' WHERE id="+std::to_string(corrupt_fact.second));
        report=store.run_self_quiz_verified(corrupt_fact.first,130,1,verified,{},&error);
        CHECK(report.corrupt==1 && report.asked==0 && !error.empty() && quality(corrupt_fact.second)==0.8 && attempts(corrupt_fact.second)==0);
        std::cout << "self-quiz checks=" << checks << " PASS; fixture=" << root.u8string() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "self-quiz FAIL: " << ex.what() << "\n";
        return 1;
    }
}
