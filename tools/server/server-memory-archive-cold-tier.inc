// Included by server-memory-archive.cpp: shares its bounded codec/storage
// primitives without introducing a second archive implementation.
static void cold_retirement_schema(sqlite_db & db) {
    db.execute("CREATE TABLE IF NOT EXISTS cold_generation_retirements ("
               "sha256 TEXT PRIMARY KEY,original_path TEXT NOT NULL,replacement_path TEXT NOT NULL,"
               "raw_bytes INTEGER NOT NULL,original_bytes INTEGER NOT NULL,original_format INTEGER NOT NULL,"
               "original_metadata TEXT NOT NULL,state TEXT NOT NULL,verified_file_sha256 TEXT NOT NULL DEFAULT '')");
}

bool archive::recompress_cold_source(const identity & id, const std::string & source_id,
                                     cold_recompression_result & result, std::string & error,
                                     const archive_cancel_fn & cancelled) {
    if (!id) { error = "cold source identity is invalid"; result = {}; return false; }
    return recompress_cold_source_at_profile(profile_dir(id), id, source_id, result, error, cancelled);
}

bool archive::recompress_cold_source_at_profile(const fs::path & profile, const identity & id,
        const std::string & source_id, cold_recompression_result & result, std::string & error,
        const archive_cancel_fn & cancelled) {
    result = {};
    error.clear();
    if (!valid_identity_part(id.conversation_id, 1024) || !valid_identity_part(id.branch_id, 512) || source_id.empty() || source_id.size() > 512) {
        error = "cold archive source identity is invalid";
        return false;
    }
    try {
        if (!fs::is_regular_file(profile / "archive.sqlite")) throw std::runtime_error("cold archive is absent");
        sqlite_db db(profile / "archive.sqlite");
        begin(db); // Serializes metadata publication with all writers.
        try {
            if (cancelled && cancelled()) throw std::runtime_error("cold archive maintenance cancelled");
            db.execute("CREATE TABLE IF NOT EXISTS cold_recompression_receipts ("
                       "sha256 TEXT PRIMARY KEY,original_path TEXT NOT NULL,replacement_path TEXT NOT NULL,"
                       "original_bytes INTEGER NOT NULL,replacement_bytes INTEGER NOT NULL,state TEXT NOT NULL)");
            auto record_state = [&](const std::string & path, uint64_t bytes, const char * state) {
                statement receipt(db, "INSERT OR IGNORE INTO cold_recompression_receipts "
                                      "(sha256,original_path,replacement_path,original_bytes,replacement_bytes,state) "
                                      "VALUES(?1,?2,?3,?4,?5,?6)");
                bind_text(receipt.value, 1, result.raw_sha256); bind_text(receipt.value, 2, result.original_path);
                bind_text(receipt.value, 3, path);
                sqlite3_bind_int64(receipt.value, 4, static_cast<sqlite3_int64>(result.original_bytes));
                sqlite3_bind_int64(receipt.value, 5, static_cast<sqlite3_int64>(bytes));
                bind_text(receipt.value, 6, state);
                if (sqlite3_step(receipt.value) != SQLITE_DONE) throw std::runtime_error("cold archive receipt failed");
                result.maintenance_state = state;
            };
            statement row(db, "SELECT b.sha256,b.relative_path,b.raw_bytes,b.compressed_bytes,b.storage_format,"
                              "b.storage_metadata FROM blobs b JOIN events e ON e.blob_sha256=b.sha256 "
                              "JOIN branch_archive_events m ON m.source_id=e.source_id "
                              "WHERE e.source_id=?1 AND m.conversation_id=?2 AND m.branch_id=?3");
            bind_text(row.value, 1, source_id);
            bind_text(row.value, 2, id.conversation_id);
            bind_text(row.value, 3, id.branch_id);
            if (sqlite3_step(row.value) != SQLITE_ROW) throw std::runtime_error("cold source is outside the branch");
            const auto hash = blob_text(row.value, 0, 64);
            const auto relative = fs::u8path(blob_text(row.value, 1, 512));
            const auto raw_signed = sqlite3_column_int64(row.value, 2);
            const auto size_signed = sqlite3_column_int64(row.value, 3);
            const int format = blob_storage_format(row.value, 4);
            const auto descriptor = blob_text(row.value, 5, 4096);
            if (raw_signed < 0 || (max_payload_bytes > 0 && uint64_t(raw_signed) > max_payload_bytes) || size_signed <= 0)
                throw std::runtime_error("cold source sizes are invalid");
            const uint64_t raw = uint64_t(raw_signed);
            const auto source = checked_blob_path(profile, relative, hash, format);
            if (fs::file_size(source) != uint64_t(size_signed)) throw std::runtime_error("cold source size changed");
            result.raw_sha256 = hash;
            result.original_path = relative.generic_u8string();
            result.original_bytes = uint64_t(size_signed);

            llama_storage::stream_options options;
            options.cache_root = root_.u8string();
            options.reserve_disk_bytes = reserve_bytes_;
            options.maximum_logical_bytes = uint64_t(mz_compressBound(static_cast<mz_ulong>(raw)));
            const uint64_t bound = llama_storage::stream_physical_size_bound(options.maximum_logical_bytes, options);
            const uint64_t used = archive_used_bytes(db, profile);
            // Retained originals and crash-orphan generations are counted.
            if (quota_bytes_ > 0 && (used > quota_bytes_ || bound > quota_bytes_ - used))
                throw std::runtime_error("cold archive transcode quota unavailable; original preserved");
            std::error_code ec;
            const auto free = fs::space(root_, ec).available;
            if (reserve_bytes_ > 0 && (ec || free < reserve_bytes_ || bound > free - reserve_bytes_))
                throw std::runtime_error("cold archive transcode disk reserve unavailable; original preserved");
            auto scratch = llama_storage::shared_workspace().try_acquire(archive_io_chunk + 8192);
            if (!scratch) throw llama_storage::workspace_busy_error("cold archive scratch unavailable");
            codec_stream compressor(true);
            mz_deflateEnd(&compressor.value);
            compressor.initialized = false;
            // Reinitialize through the same budget-accounted allocator.
            if (mz_deflateInit(&compressor.value, MZ_BEST_COMPRESSION) != MZ_OK)
                throw std::runtime_error("cold archive codec initialization failed");
            compressor.initialized = true;
            std::array<unsigned char, archive_io_chunk> output{};
            const auto directory = source.parent_path();
            archive_directory_pins pins(directory);
            const auto nonce = digest(anonymous_branch_nonce()).substr(0, 24);
            const auto temporary = directory / (hash + ".tmp-" + nonce);
            const auto final = directory / (hash + ".sdeflate-v1-" + nonce);
            auto writer = llama_storage::stream_writer::create(temporary.u8string(), options);
            auto pump = [&](const unsigned char * bytes, size_t n, bool finish) {
                if (cancelled && cancelled()) throw std::runtime_error("cold archive maintenance cancelled");
                compressor.value.next_in = bytes;
                compressor.value.avail_in = static_cast<unsigned>(n);
                do {
                    compressor.value.next_out = output.data();
                    compressor.value.avail_out = static_cast<unsigned>(output.size());
                    const auto before = compressor.value.avail_in;
                    const int code = mz_deflate(&compressor.value, finish ? MZ_FINISH : MZ_NO_FLUSH);
                    const size_t produced = output.size() - compressor.value.avail_out;
                    if (produced) writer->append(output.data(), produced);
                    if (code == MZ_STREAM_END) return;
                    if (code != MZ_OK || (!produced && before == compressor.value.avail_in))
                        throw std::runtime_error("cold archive transcode made no progress");
                } while (finish || compressor.value.avail_in);
            };
            read_blob(source, raw, hash, format, descriptor, root_, false,
                      [&](const unsigned char * bytes, size_t n) { pump(bytes, n, false); });
            pump(nullptr, 0, true); // Old source SHA is verified before publication.
            const auto stored = writer->finish();
            if (stored.physical_bytes > bound) throw std::runtime_error("cold archive exceeded physical admission");
            // Refuse a non-beneficial generation before it becomes an orphan.
            result.replacement_bytes = stored.physical_bytes;
            if (stored.physical_bytes >= result.original_bytes) {
                record_state("", stored.physical_bytes, "verified_no_gain");
                result.verified = true;
                commit(db);
                return true;
            }
            writer->publish_as(final.u8string());
            const auto metadata = storage_metadata(stored);
            read_blob(final, raw, hash, 1, metadata, root_, false);
            if (cancelled && cancelled()) throw std::runtime_error("cold archive maintenance cancelled before commit");
            const auto replacement = fs::path("blobs") / hash.substr(0, 2) / final.filename();
            statement update(db, "UPDATE blobs SET relative_path=?1,compressed_bytes=?2,storage_format=1,"
                                 "storage_metadata=?3 WHERE sha256=?4 AND relative_path=?5");
            bind_text(update.value, 1, replacement.generic_u8string());
            sqlite3_bind_int64(update.value, 2, static_cast<sqlite3_int64>(stored.physical_bytes));
            bind_text(update.value, 3, metadata);
            bind_text(update.value, 4, hash);
            bind_text(update.value, 5, relative.generic_u8string());
            if (sqlite3_step(update.value) != SQLITE_DONE || sqlite3_changes(db.handle) != 1)
                throw std::runtime_error("cold archive publication identity changed");
            cold_retirement_schema(db);
            // Persist the exact original descriptor in the SAME transaction as publication.
            // Old receipts without this journal cannot be upgraded by guessing metadata.
            statement journal(db, "INSERT OR IGNORE INTO cold_generation_retirements "
                                  "(sha256,original_path,replacement_path,raw_bytes,original_bytes,original_format,original_metadata,state) "
                                  "VALUES(?1,?2,?3,?4,?5,?6,?7,'retained')");
            bind_text(journal.value, 1, hash); bind_text(journal.value, 2, relative.generic_u8string());
            bind_text(journal.value, 3, replacement.generic_u8string());
            sqlite3_bind_int64(journal.value, 4, static_cast<sqlite3_int64>(raw));
            sqlite3_bind_int64(journal.value, 5, size_signed); sqlite3_bind_int(journal.value, 6, format);
            bind_text(journal.value, 7, descriptor);
            if (sqlite3_step(journal.value) != SQLITE_DONE) throw std::runtime_error("cold retirement journal failed");
            record_state(replacement.generic_u8string(), stored.physical_bytes, "replacement_verified_original_retained_requires_reader_quiescence");
            commit(db);
            result.verified = true;
            result.replaced = true;
            result.replacement_path = replacement.generic_u8string();
            return true;
        } catch (...) { rollback(db); throw; }
    } catch (const std::exception & ex) {
        result.verified = false;
        result.replaced = false;
        error = ex.what();
        return false;
    }
}

std::vector<std::string> archive::find_cold_sources(const identity & id, int64_t created_before_ms,
                                                   size_t limit, std::string & error) {
    error.clear();
    std::vector<std::string> result;
    if (!id || created_before_ms < 0 || !limit || limit > 256) {
        error = "cold candidate scope, cutoff or bounded page size is invalid";
        return result;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) return result;
        sqlite_read_db db(profile / "archive.sqlite");
        db.execute("BEGIN"); // Schema existence and candidate rows share one read snapshot.
        // Read-only candidate discovery does not create maintenance state.
        statement table(db, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cold_recompression_receipts'");
        const bool receipts_exist = sqlite3_step(table.value) == SQLITE_ROW;
        std::string sql = "SELECT MIN(e.source_id) FROM events e JOIN blobs b ON b.sha256=e.blob_sha256 "
                          "JOIN branch_archive_events m ON m.source_id=e.source_id "
                          "WHERE m.conversation_id=?1 AND m.branch_id=?2 ";
        if (receipts_exist) sql += "AND NOT EXISTS(SELECT 1 FROM cold_recompression_receipts c WHERE c.sha256=b.sha256) ";
        sql += "GROUP BY b.sha256 HAVING MAX(e.created_ms)<=?3 ORDER BY MIN(e.created_ms),b.sha256 LIMIT ?4";
        statement rows(db, sql.c_str());
        bind_text(rows.value, 1, id.conversation_id); bind_text(rows.value, 2, id.branch_id);
        sqlite3_bind_int64(rows.value, 3, created_before_ms);
        sqlite3_bind_int64(rows.value, 4, static_cast<sqlite3_int64>(limit));
        while (true) {
            const int code = sqlite3_step(rows.value);
            if (code == SQLITE_DONE) break;
            if (code != SQLITE_ROW) throw std::runtime_error("cold archive candidate query failed");
            result.push_back(blob_text(rows.value, 0, 512));
        }
    } catch (const std::exception & ex) { error = ex.what(); result.clear(); }
    return result;
}
bool archive::declare_cooperative_blob_readers(const identity & id, std::string & error) {
    error.clear();
    if (!id) { error = "archive reader declaration requires a profile"; return false; }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) throw std::runtime_error("archive is absent");
        archive_blob_lease fence(profile, archive_blob_lease::mode::exclusive);
        sqlite_db db(profile / "archive.sqlite", &fence);
        begin(db);
        try {
            db.execute("CREATE TABLE IF NOT EXISTS archive_blob_reader_protocol (id INTEGER PRIMARY KEY CHECK(id=1),protocol INTEGER NOT NULL CHECK(protocol=1))");
            db.execute("INSERT OR IGNORE INTO archive_blob_reader_protocol(id,protocol) VALUES(1,1)");
            commit(db);
        } catch (...) { rollback(db); throw; }
        return true;
    } catch (const std::exception & ex) { error = ex.what(); return false; }
}

// A file is verified while its content is pinned against writes/replacement.
// The delete-capable handle is reopened and hashed again, avoiding a path-based
// remove after verification. Directory pins reject replacement/reparse parents.
#if defined(_WIN32)
class cold_retirement_file {
    HANDLE handle = INVALID_HANDLE_VALUE;
  public:
    explicit cold_retirement_file(const fs::path & path, bool deleting) {
        handle = CreateFileW(path.c_str(), GENERIC_READ | (deleting ? DELETE : 0), FILE_SHARE_READ,
                             nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (handle == INVALID_HANDLE_VALUE) throw std::runtime_error("cold original cannot be pinned for retirement");
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(handle, &info) || info.nNumberOfLinks != 1 ||
            (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
            CloseHandle(handle); handle = INVALID_HANDLE_VALUE;
            throw std::runtime_error("cold original is not a single-link regular file");
        }
    }
    ~cold_retirement_file() { if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle); }
    std::string hash(uint64_t expected_bytes, const archive_cancel_fn & cancelled) {
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(handle, &size) || size.QuadPart < 0 || uint64_t(size.QuadPart) != expected_bytes)
            throw std::runtime_error("cold original physical size changed");
        manifest_sha256_builder sha;
        std::array<unsigned char, archive_io_chunk> bytes{};
        uint64_t remaining = expected_bytes;
        while (remaining) {
            if (cancelled && cancelled()) throw std::runtime_error("cold retirement cancelled");
            DWORD n = 0;
            if (!ReadFile(handle, bytes.data(), DWORD(std::min<uint64_t>(remaining, bytes.size())), &n, nullptr) || !n)
                throw std::runtime_error("cold original physical hash read failed");
            sha.bytes(bytes.data(), n); remaining -= n;
        }
        return sha.finish();
    }
    void remove() {
        FILE_DISPOSITION_INFO disposition{}; disposition.DeleteFile = TRUE;
        if (!SetFileInformationByHandle(handle, FileDispositionInfo, &disposition, sizeof(disposition)))
            throw std::runtime_error("cold original handle deletion refused");
        CloseHandle(handle); handle = INVALID_HANDLE_VALUE;
    }
};
#endif

bool archive::retire_cold_source(const identity & id, const std::string & source_id,
                                 cold_retirement_result & result, std::string & error,
                                 const archive_cancel_fn & cancelled) {
    if (!id) { error = "cold source identity is invalid"; result = {}; return false; }
    return retire_cold_source_at_profile(profile_dir(id), id, source_id, result, error, cancelled);
}

bool archive::retire_cold_source_at_profile(const fs::path & profile, const identity & id,
        const std::string & source_id, cold_retirement_result & result, std::string & error,
        const archive_cancel_fn & cancelled) {
    result = {}; error.clear();
    if (!valid_identity_part(id.conversation_id, 1024) || !valid_identity_part(id.branch_id, 512) || source_id.empty() || source_id.size() > 512) {
        error = "cold retirement source identity is invalid"; return false;
    }
    try {
        if (!fs::is_regular_file(profile / "archive.sqlite")) throw std::runtime_error("cold archive is absent");
        // This fence precedes every metadata snapshot and persists through the
        // durable intent, exact-file deletion and completed receipt.
        archive_blob_lease fence(profile, archive_blob_lease::mode::exclusive);
        sqlite_db db(profile / "archive.sqlite", &fence);
        begin(db);
        try {
            if (cancelled && cancelled()) throw std::runtime_error("cold retirement cancelled");
            statement protocol_table(db, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='archive_blob_reader_protocol'");
            if (sqlite3_step(protocol_table.value) != SQLITE_ROW) {
                result.maintenance_state = "retained_legacy_readers_not_excluded"; commit(db); return true;
            }
            statement protocol(db, "SELECT protocol FROM archive_blob_reader_protocol WHERE id=1");
            if (sqlite3_step(protocol.value) != SQLITE_ROW || sqlite3_column_int(protocol.value, 0) != 1) {
                result.maintenance_state = "retained_legacy_readers_not_excluded"; commit(db); return true;
            }
            statement journal_table(db, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cold_generation_retirements'");
            if (sqlite3_step(journal_table.value) != SQLITE_ROW) {
                result.maintenance_state = "retained_legacy_descriptor_unavailable"; commit(db); return true;
            }
            statement row(db, "SELECT b.sha256,b.relative_path,b.raw_bytes,b.compressed_bytes,b.storage_format,b.storage_metadata,"
                              "j.original_path,j.replacement_path,j.raw_bytes,j.original_bytes,j.original_format,j.original_metadata,j.state,j.verified_file_sha256 "
                              "FROM blobs b JOIN events e ON e.blob_sha256=b.sha256 "
                              "JOIN branch_archive_events m ON m.source_id=e.source_id "
                              "LEFT JOIN cold_generation_retirements j ON j.sha256=b.sha256 "
                              "WHERE e.source_id=?1 AND m.conversation_id=?2 AND m.branch_id=?3");
            bind_text(row.value, 1, source_id); bind_text(row.value, 2, id.conversation_id); bind_text(row.value, 3, id.branch_id);
            if (sqlite3_step(row.value) != SQLITE_ROW) throw std::runtime_error("cold retirement source is outside branch");
            if (sqlite3_column_type(row.value, 6) == SQLITE_NULL) {
                result.maintenance_state = "retained_legacy_descriptor_unavailable"; commit(db); return true;
            }
            const auto hash = blob_text(row.value, 0, 64);
            const auto current_relative = blob_text(row.value, 1, 512);
            const auto raw_signed = sqlite3_column_int64(row.value, 2);
            const auto current_bytes = sqlite3_column_int64(row.value, 3);
            const int current_format = blob_storage_format(row.value, 4);
            const auto current_metadata = blob_text(row.value, 5, 4096);
            const auto old_relative = blob_text(row.value, 6, 512);
            const auto replacement = blob_text(row.value, 7, 512);
            const auto old_raw = sqlite3_column_int64(row.value, 8);
            const auto old_bytes = sqlite3_column_int64(row.value, 9);
            const int old_format = blob_storage_format(row.value, 10);
            const auto old_metadata = blob_text(row.value, 11, 4096);
            const auto state = blob_text(row.value, 12, 64);
            const auto persisted_sha = blob_text(row.value, 13, 64);
            if (raw_signed < 0 || (max_payload_bytes > 0 && uint64_t(raw_signed) > max_payload_bytes) || old_raw != raw_signed ||
                current_bytes <= 0 || old_bytes <= current_bytes || old_relative == current_relative || replacement != current_relative ||
                (state != "retained" && state != "retire_intent" && state != "retired"))
                throw std::runtime_error("cold retirement journal/current identity mismatch");
            const auto current = checked_blob_path(profile, fs::u8path(current_relative), hash, current_format);
            const auto original = checked_blob_path(profile, fs::u8path(old_relative), hash, old_format);
            archive_directory_pins pins(original.parent_path());
            if (fs::file_size(current) != uint64_t(current_bytes)) throw std::runtime_error("cold current size changed");
            auto verify_cancelled = [&](const unsigned char *, size_t) {
                if (cancelled && cancelled()) throw std::runtime_error("cold retirement cancelled during verification");
            };
            read_blob(current, uint64_t(raw_signed), hash, current_format, current_metadata, root_, false, verify_cancelled);
            result.verified = true;
            if (state == "retired") {
                if (fs::exists(original)) throw std::runtime_error("cold retired original unexpectedly exists");
                result.retired = true; result.maintenance_state = "retired"; commit(db); return true;
            }
            std::error_code ec;
            const bool exists = fs::exists(original, ec);
            if (ec) throw std::runtime_error("cold original existence cannot be verified");
            if (!exists) {
                if (state != "retire_intent" || !hex64(persisted_sha))
                    throw std::runtime_error("cold original absent without durable verified retirement intent");
                result.recovered = true;
            } else {
#if defined(_WIN32)
                std::string physical_sha;
                {
                    cold_retirement_file pin(original, false);
                    physical_sha = pin.hash(uint64_t(old_bytes), cancelled);
                    read_blob(original, uint64_t(raw_signed), hash, old_format, old_metadata, root_, false, verify_cancelled);
                }
                if (state == "retire_intent" && physical_sha != persisted_sha)
                    throw std::runtime_error("cold retirement intent file changed");
                if (cancelled && cancelled()) throw std::runtime_error("cold retirement cancelled before intent");
                statement intent(db, "UPDATE cold_generation_retirements SET state='retire_intent',verified_file_sha256=?2 WHERE sha256=?1");
                bind_text(intent.value, 1, hash); bind_text(intent.value, 2, physical_sha);
                if (sqlite3_step(intent.value) != SQLITE_DONE || sqlite3_changes(db.handle) != 1)
                    throw std::runtime_error("cold retirement intent publication failed");
                commit(db); // Recovery journal is durable BEFORE any file removal.
                if (cancelled && cancelled()) throw std::runtime_error("cold retirement cancelled after intent");
                cold_retirement_file deleting(original, true);
                if (deleting.hash(uint64_t(old_bytes), cancelled) != physical_sha)
                    throw std::runtime_error("cold original changed before handle deletion");
                // Reacquire write serialization before physical removal. Other
                // processes cannot pass the reader fence while the intent is durable.
                if (cancelled && cancelled()) throw std::runtime_error("cold retirement cancelled before file removal");
                begin(db);
                deleting.remove();
                if (fs::exists(original)) throw std::runtime_error("cold retirement did not release original path");
                result.retired_bytes = uint64_t(old_bytes);
#else
                throw std::runtime_error("cold file retirement is not qualified on this platform");
#endif
            }
            statement done(db, "UPDATE cold_generation_retirements SET state='retired' WHERE sha256=?1 AND state='retire_intent'");
            bind_text(done.value, 1, hash);
            if (sqlite3_step(done.value) != SQLITE_DONE || sqlite3_changes(db.handle) != 1)
                throw std::runtime_error("cold retirement completion receipt failed");
            // Preserve the original recompression receipt; this durable journal
            // supplements its original/replacement evidence rather than replacing it.
            commit(db); result.retired = true; result.maintenance_state = "retired"; return true;
        } catch (...) { rollback(db); throw; }
    } catch (const std::exception & ex) {
        error = ex.what();
        if (dynamic_cast<const archive_blob_reader_busy *>(&ex)) result.maintenance_state = "reader_busy";
        else if (error.find("cancelled") != std::string::npos) result.maintenance_state = "cancelled";
        else result.maintenance_state = "retained_error";
        return false;
    }
}

bool archive::cooperative_blob_readers_declared(const identity & id, std::string & error) {
    error.clear();
    if (!id) { error = "archive reader protocol query requires a profile"; return false; }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) return false;
        sqlite_read_db db(profile / "archive.sqlite");
        db.execute("BEGIN"); // Schema existence and candidate rows share one read snapshot.
        statement table(db, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='archive_blob_reader_protocol'");
        if (sqlite3_step(table.value) != SQLITE_ROW) return false;
        statement row(db, "SELECT protocol FROM archive_blob_reader_protocol WHERE id=1");
        return sqlite3_step(row.value) == SQLITE_ROW && sqlite3_column_int(row.value, 0) == 1;
    } catch (const std::exception & ex) { error = ex.what(); return false; }
}

std::vector<std::string> archive::find_cold_retirements(const identity & id, size_t limit, std::string & error) {
    error.clear(); std::vector<std::string> result;
    if (!id || !limit || limit > 256) { error = "cold retirement page scope or limit is invalid"; return result; }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) return result;
        sqlite_read_db db(profile / "archive.sqlite");
        db.execute("BEGIN"); // Schema existence and candidate rows share one read snapshot.
        statement table(db, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cold_generation_retirements'");
        if (sqlite3_step(table.value) != SQLITE_ROW) return result;
        statement rows(db, "SELECT MIN(e.source_id) FROM cold_generation_retirements j "
                           "JOIN blobs b ON b.sha256=j.sha256 JOIN events e ON e.blob_sha256=b.sha256 "
                           "JOIN branch_archive_events m ON m.source_id=e.source_id "
                           "WHERE m.conversation_id=?1 AND m.branch_id=?2 AND j.state IN ('retained','retire_intent') "
                           "AND j.replacement_path=b.relative_path AND j.original_path<>b.relative_path "
                           "AND j.raw_bytes=b.raw_bytes AND j.original_bytes>b.compressed_bytes "
                           "GROUP BY b.sha256 ORDER BY b.sha256 LIMIT ?3");
        bind_text(rows.value, 1, id.conversation_id); bind_text(rows.value, 2, id.branch_id);
        sqlite3_bind_int64(rows.value, 3, static_cast<sqlite3_int64>(limit));
        int code;
        while ((code = sqlite3_step(rows.value)) == SQLITE_ROW) result.push_back(blob_text(rows.value, 0, 512));
        if (code != SQLITE_DONE) throw std::runtime_error("cold retirement discovery failed");
    } catch (const std::exception & ex) { error = ex.what(); result.clear(); }
    return result;
}

std::vector<archive::cold_maintenance_candidate> archive::find_cold_maintenance(
        const std::string & profile_id, int64_t created_before_ms, size_t limit, std::string & error) {
    error.clear(); std::vector<cold_maintenance_candidate> result;
    identity profile_scope{profile_id, "maintenance", "main"};
    if (!profile_scope || created_before_ms < 0 || !limit || limit > 256) {
        error = "cold maintenance profile, cutoff or page limit is invalid"; return result;
    }
    try {
        const auto profile = profile_dir(profile_scope);
        if (!fs::is_regular_file(profile / "archive.sqlite")) return result;
        sqlite_read_db db(profile / "archive.sqlite");
        db.execute("BEGIN"); // Schema existence and candidate rows share one read snapshot.
        auto has_table = [&](const char * name) {
            statement table(db, "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1");
            bind_text(table.value, 1, name); return sqlite3_step(table.value) == SQLITE_ROW;
        };
        const bool journal = has_table("cold_generation_retirements");
        const bool receipts = has_table("cold_recompression_receipts");
        const std::string pending = journal ?
            "(j.state IN ('retained','retire_intent') AND j.replacement_path=b.relative_path AND j.original_path<>b.relative_path AND j.raw_bytes=b.raw_bytes AND j.original_bytes>b.compressed_bytes)" : "0";
        std::string sql = "WITH candidates AS (SELECT m.conversation_id,m.branch_id,e.source_id,b.sha256," + pending +
            " AS pending,(SELECT MAX(age.created_ms) FROM events age WHERE age.blob_sha256=b.sha256) AS latest,"
            "ROW_NUMBER() OVER(PARTITION BY b.sha256 ORDER BY m.conversation_id,m.branch_id,e.source_id) AS member "
            "FROM blobs b JOIN events e ON e.blob_sha256=b.sha256 JOIN branch_archive_events m ON m.source_id=e.source_id ";
        if (journal) sql += "LEFT JOIN cold_generation_retirements j ON j.sha256=b.sha256 ";
        sql += "WHERE " + pending + " OR (";
        if (receipts) sql += "NOT EXISTS(SELECT 1 FROM cold_recompression_receipts r WHERE r.sha256=b.sha256) AND ";
        sql += "(SELECT MAX(age.created_ms) FROM events age WHERE age.blob_sha256=b.sha256)<=?1)) "
               "SELECT conversation_id,branch_id,source_id,pending FROM candidates WHERE member=1 "
               "ORDER BY pending DESC,latest,sha256 LIMIT ?2";
        statement rows(db, sql.c_str()); sqlite3_bind_int64(rows.value, 1, created_before_ms);
        sqlite3_bind_int64(rows.value, 2, static_cast<sqlite3_int64>(limit));
        int code;
        while ((code = sqlite3_step(rows.value)) == SQLITE_ROW) {
            cold_maintenance_candidate c;
            c.scope = {profile_id, blob_text(rows.value, 0, 512), blob_text(rows.value, 1, 512)};
            c.source_id = blob_text(rows.value, 2, 512); c.pending_retirement = sqlite3_column_int(rows.value, 3) == 1;
            result.push_back(std::move(c));
        }
        if (code != SQLITE_DONE) throw std::runtime_error("cold profile maintenance discovery failed");
    } catch (const std::exception & ex) { error = ex.what(); result.clear(); }
    return result;
}

// Direct hash children are storage capabilities, never reconstructed profile IDs.
// Check every existing ancestor before directory pins (which may create paths).
static bool cold_safe_existing_path(const fs::path & path, bool directory) {
    const auto absolute = fs::absolute(path).lexically_normal();
    fs::path current = absolute.root_path();
    for (const auto & part : absolute.relative_path()) {
        current /= part;
        std::error_code ec;
        const auto status = fs::symlink_status(current, ec);
        if (ec || fs::is_symlink(status) || !fs::exists(status)) return false;
#if defined(_WIN32)
        const auto attrs = GetFileAttributesW(current.c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT)) return false;
#endif
    }
    return directory ? fs::is_directory(absolute) : fs::is_regular_file(absolute);
}

struct cold_storage_member {
    identity scope; // profile_id intentionally absent: the private path is the capability.
    std::string source, key;
    bool pending = false;
};

static bool cold_storage_candidate(const fs::path & profile, int64_t cutoff,
        bool pending_only, const std::string & after, cold_storage_member & member, bool * qualified = nullptr) {
    if (qualified) *qualified = false;
    if (!cold_safe_existing_path(profile / "archive.sqlite", false)) return false;
    sqlite_read_db db(profile / "archive.sqlite");
    db.execute("BEGIN");
    auto table = [&](const char * name) {
        statement q(db, "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1");
        bind_text(q.value, 1, name); return sqlite3_step(q.value) == SQLITE_ROW;
    };
    // Never auto-adopt legacy archives, even if they contain maintenance receipts.
    if (!table("archive_blob_reader_protocol")) return false;
    statement epoch(db, "SELECT protocol FROM archive_blob_reader_protocol WHERE id=1");
    if (sqlite3_step(epoch.value) != SQLITE_ROW || sqlite3_column_int(epoch.value, 0) != 1) return false;
    if (qualified) *qualified = true;
    const bool journal = table("cold_generation_retirements");
    const bool receipts = table("cold_recompression_receipts");
    if (pending_only && !journal) return false;
    std::string sql = "SELECT m.conversation_id,m.branch_id,e.source_id,b.sha256 FROM blobs b "
        "JOIN events e ON e.blob_sha256=b.sha256 JOIN branch_archive_events m ON m.source_id=e.source_id ";
    if (pending_only) sql += "JOIN cold_generation_retirements j ON j.sha256=b.sha256 ";
    sql += "WHERE b.sha256>?1 ";
    if (pending_only) sql += "AND j.state IN ('retained','retire_intent') AND j.replacement_path=b.relative_path "
        "AND j.original_path<>b.relative_path AND j.raw_bytes=b.raw_bytes AND j.original_bytes>b.compressed_bytes ";
    else {
        if (receipts) sql += "AND NOT EXISTS(SELECT 1 FROM cold_recompression_receipts r WHERE r.sha256=b.sha256) ";
        sql += "AND (SELECT MAX(age.created_ms) FROM events age WHERE age.blob_sha256=b.sha256)<=?2 ";
    }
    sql += "ORDER BY b.sha256,m.conversation_id,m.branch_id,e.source_id LIMIT 1";
    statement rows(db, sql.c_str()); bind_text(rows.value, 1, after);
    if (!pending_only) sqlite3_bind_int64(rows.value, 2, cutoff);
    const auto code = sqlite3_step(rows.value);
    if (code == SQLITE_DONE) return false;
    if (code != SQLITE_ROW) throw std::runtime_error("cold root candidate discovery failed");
    member.scope.conversation_id = blob_text(rows.value, 0, 1024);
    member.scope.branch_id = blob_text(rows.value, 1, 512);
    member.source = blob_text(rows.value, 2, 512);
    member.key = blob_text(rows.value, 3, 64);
    member.pending = pending_only;
    if (!hex64(member.key) || !valid_identity_part(member.scope.conversation_id, 1024) ||
        !valid_identity_part(member.scope.branch_id, 512)) throw std::runtime_error("cold root member is invalid");
    return true;
}

bool archive::cold_unit_at_profile(const fs::path & profile, const identity & scope,
        const std::string & source, bool pending, cold_autonomous_result & result,
        std::string & error, const archive_cancel_fn & cancelled) {
    result.profile_hash = profile.filename().u8string();
    result.conversation_id = scope.conversation_id; result.branch_id = scope.branch_id;
    result.source_id = source; result.worked = true;
    if (!pending) {
        cold_recompression_result compressed;
        if (!recompress_cold_source_at_profile(profile, scope, source, compressed, error, cancelled)) {
            result.cancelled = cancelled && cancelled();
            result.maintenance_state = result.cancelled ? "cancelled" : "retained_error";
            return false;
        }
        result.original_bytes = compressed.original_bytes; result.replacement_bytes = compressed.replacement_bytes;
        result.raw_sha256 = compressed.raw_sha256; result.recompressed = compressed.replaced;
        result.maintenance_state = compressed.maintenance_state;
        if (!compressed.replaced) return true;
    } else {
        // Reporting only: exact retirement independently revalidates descriptors.
        sqlite_read_db db(profile / "archive.sqlite");
        statement sizes(db, "SELECT j.original_bytes,b.compressed_bytes,b.sha256 FROM cold_generation_retirements j "
            "JOIN blobs b ON b.sha256=j.sha256 JOIN events e ON e.blob_sha256=b.sha256 WHERE e.source_id=?1");
        bind_text(sizes.value, 1, source);
        if (sqlite3_step(sizes.value) == SQLITE_ROW) {
            result.original_bytes = uint64_t(sqlite3_column_int64(sizes.value, 0));
            result.replacement_bytes = uint64_t(sqlite3_column_int64(sizes.value, 1));
            result.raw_sha256 = blob_text(sizes.value, 2, 64);
        }
    }
    cold_retirement_result retired;
    const bool ok = retire_cold_source_at_profile(profile, scope, source, retired, error, cancelled);
    result.retired = retired.retired; result.retired_bytes = retired.retired_bytes; result.maintenance_state = retired.maintenance_state;
    result.cancelled = retired.maintenance_state == "cancelled";
    return ok;
}

bool archive::run_cold_maintenance_step(int64_t cutoff, cold_autonomous_cursor & cursor,
        cold_autonomous_result & result, std::string & error, const archive_cancel_fn & cancelled) {
    result = {}; error.clear();
    if (cutoff < 0 || (!cursor.profile_hash.empty() && !hex64(cursor.profile_hash)) ||
        (!cursor.source_key.empty() && !hex64(cursor.source_key))) {
        error = "invalid cold autonomous cursor or cutoff"; return false;
    }
    try {
        if (cancelled && cancelled()) { result.cancelled = true; result.more = true; return true; }
        if (!cold_safe_existing_path(root_, true)) return true;
        archive_directory_pins root_pins(root_);
        // Root-local, permanent OS lease; same protocol primitive, distinct root
        // inode from every profile reader lease. Crashes release it automatically.
        archive_blob_lease root_lease(root_, archive_blob_lease::mode::exclusive);
        // Bounded keyset inventory: at most 17 names retained, 16 DBs visited.
        // OS directory traversal is cancellable per entry; no payload is loaded.
        std::set<std::string> children;
        for (const auto & entry : fs::directory_iterator(root_)) {
            if (cancelled && cancelled()) { result.cancelled = true; result.more = true; return true; }
            const auto name = entry.path().filename().u8string();
            if (!hex64(name) || name < cursor.profile_hash) continue;
            if (!cold_safe_existing_path(entry.path(), true)) continue;
            children.insert(name);
            if (children.size() > 17) children.erase(std::prev(children.end()));
        }
        size_t visited = 0;
        for (const auto & name : children) {
            if (visited++ == 16) { result.more = true; return true; }
            if (cancelled && cancelled()) { result.cancelled = true; result.more = true; return true; }
            const auto after = name == cursor.profile_hash ? cursor.source_key : std::string();
            cursor.profile_hash = name; cursor.source_key.clear();
            const auto profile = root_ / name;
            if (!cold_safe_existing_path(profile, true)) continue;
            archive_directory_pins profile_pins(profile);
            cold_storage_member member;
            try {
                if (!cold_storage_candidate(profile, cutoff, cursor.pending_phase, after, member)) continue;
            } catch (const std::exception & ex) {
                // Advance past a bad profile before returning; it cannot starve peers.
                cursor.source_key = std::string(64, 'f'); result.more = true;
                error = ex.what(); result.profile_hash = name; result.maintenance_state = "discovery_error"; return false;
            }
            cursor.source_key = member.key; result.more = true;
            return cold_unit_at_profile(profile, member.scope, member.source, member.pending, result, error, cancelled);
        }
        cursor.profile_hash.clear(); cursor.source_key.clear();
        if (cursor.pending_phase) { cursor.pending_phase = false; result.more = true; }
        else { cursor.pending_phase = true; result.maintenance_state = "sweep_complete"; }
        return true;
    } catch (const archive_blob_reader_busy &) {
        result.lease_busy = true; result.maintenance_state = "root_lease_busy"; return true;
    } catch (const std::exception & ex) { error = ex.what(); return false; }
}

bool archive::run_profile_cold_maintenance_step(const identity & id, int64_t cutoff,
        cold_autonomous_result & result, std::string & error, const archive_cancel_fn & cancelled) {
    result = {}; error.clear();
    if (!id || cutoff < 0) { error = "invalid cold profile scope or cutoff"; return false; }
    try {
        if (cancelled && cancelled()) { result.cancelled = true; result.more = true; return true; }
        if (!cold_safe_existing_path(root_, true)) return true;
        archive_directory_pins root_pins(root_);
        archive_blob_lease root_lease(root_, archive_blob_lease::mode::exclusive);
        const auto profile = profile_dir(id);
        if (!cold_safe_existing_path(profile, true)) return true;
        archive_directory_pins profile_pins(profile);
        result.profile_hash = profile.filename().u8string();
        cold_storage_member member; bool qualified = false;
        if (!cold_storage_candidate(profile, cutoff, true, "", member, &qualified) &&
            !cold_storage_candidate(profile, cutoff, false, "", member, &qualified)) {
            result.maintenance_state = qualified ? "nothing_eligible" : "cooperative_reader_epoch_unavailable";
            return true;
        }
        member.scope.profile_id = id.profile_id;
        const bool ok = cold_unit_at_profile(profile, member.scope, member.source, member.pending, result, error, cancelled);
        result.more = ok || result.cancelled || result.maintenance_state == "reader_busy";
        return ok;
    } catch (const archive_blob_reader_busy &) {
        result.lease_busy = true; result.maintenance_state = "root_lease_busy"; return true;
    } catch (const std::exception & ex) { error = ex.what(); return false; }
}
