#ifdef GITM_WITH_DCGM

#include "dcgm_gpu_source.h"

#include <unistd.h>

#include <cmath>

#include "dcgm_agent.h"
#include "dcgm_structs.h"

namespace gitm {

namespace {

constexpr double kMaxKeepAgeS = 30.0;  // the host engine's cache only needs to outlive a tick or two
constexpr int kMaxKeepSamples = 4;

std::string dcgm_error(const char* what, dcgmReturn_t r) { return std::string(what) + ": " + errorString(r); }

// DCGM marks "no value" (not supported, not permitted, not sampled yet) with values at or above
// the BLANK bases rather than with an error status. The first sample of a profiling field is one.
bool blank(const dcgmFieldValue_v2& v) {
    switch (v.fieldType) {
        case DCGM_FT_INT64: return v.value.i64 >= DCGM_INT64_BLANK;
        case DCGM_FT_DOUBLE: return std::isnan(v.value.dbl) || v.value.dbl >= DCGM_FP64_BLANK;
        default: return true;  // strings and blobs are not metrics
    }
}

double as_double(const dcgmFieldValue_v2& v) {
    return v.fieldType == DCGM_FT_INT64 ? static_cast<double>(v.value.i64) : v.value.dbl;
}

}  // namespace

struct DcgmGpuSource::Impl {
    std::vector<unsigned short> gpu_fields, link_fields;
    std::string host;
    long long update_freq_us;

    bool initialized = false;
    dcgmHandle_t handle = 0;
    dcgmGpuGrp_t gpu_group = 0, link_group = 0;
    dcgmFieldGrp_t gpu_field_group = 0, link_field_group = 0;
    bool gpu_group_made = false, link_group_made = false, gpu_fg_made = false, link_fg_made = false;
    bool gpu_watched = false, link_watched = false;
    bool connected = false;
    unsigned generation = 0;  // bumps on each reconnect so the group names of a restored session are new

    std::vector<dcgmGroupEntityPair_t> gpu_entities, link_entities;
    // Preallocated once: a dcgmFieldValue_v2 is about 4 KB, and the read path must not allocate.
    std::vector<dcgmFieldValue_v2> gpu_values, link_values;
};

DcgmGpuSource::DcgmGpuSource(std::vector<std::uint32_t> gpu_field_ids, std::vector<std::uint32_t> link_field_ids,
                             std::string host, long long update_freq_us)
    : impl_(std::make_unique<Impl>()) {
    for (const auto id : gpu_field_ids) impl_->gpu_fields.push_back(static_cast<unsigned short>(id));
    for (const auto id : link_field_ids) impl_->link_fields.push_back(static_cast<unsigned short>(id));
    impl_->host = std::move(host);
    impl_->update_freq_us = update_freq_us;
}

DcgmGpuSource::~DcgmGpuSource() {
    release();
    if (impl_->initialized) dcgmShutdown();
}

// Destroys what this source created in the host engine and drops the connection. Against a host
// engine that has gone away the calls fail, which is fine: its groups went with it.
void DcgmGpuSource::release() {
    auto& m = *impl_;
    if (m.connected) {
        if (m.gpu_watched) dcgmUnwatchFields(m.handle, m.gpu_group, m.gpu_field_group);
        if (m.link_watched) dcgmUnwatchFields(m.handle, m.link_group, m.link_field_group);
        if (m.gpu_fg_made) dcgmFieldGroupDestroy(m.handle, m.gpu_field_group);
        if (m.link_fg_made) dcgmFieldGroupDestroy(m.handle, m.link_field_group);
        if (m.gpu_group_made) dcgmGroupDestroy(m.handle, m.gpu_group);
        if (m.link_group_made) dcgmGroupDestroy(m.handle, m.link_group);
        dcgmDisconnect(m.handle);
    }
    m.connected = false;
    m.gpu_group_made = m.link_group_made = m.gpu_fg_made = m.link_fg_made = false;
    m.gpu_watched = m.link_watched = false;
    m.gpu_entities.clear();
    m.link_entities.clear();
    m.gpu_values.clear();
    m.link_values.clear();
}

bool DcgmGpuSource::reconnect() {
    release();
    ++impl_->generation;
    return setup();
}

int DcgmGpuSource::device_count() const { return static_cast<int>(impl_->gpu_entities.size()); }
int DcgmGpuSource::link_count() const { return static_cast<int>(impl_->link_entities.size()); }

bool DcgmGpuSource::init() {
    auto& m = *impl_;
    dcgmReturn_t r = dcgmInit();
    if (r != DCGM_ST_OK) {
        error_ = dcgm_error("dcgmInit", r);
        return false;
    }
    m.initialized = true;
    return setup();
}

// Connects, discovers the GPUs and links, and creates the groups and watches. Used by init() and,
// after the host engine restarted, by reconnect().
bool DcgmGpuSource::setup() {
    auto& m = *impl_;
    dcgmReturn_t r = dcgmConnect(m.host.c_str(), &m.handle);
    if (r != DCGM_ST_OK) {
        error_ = dcgm_error(("cannot connect to nv-hostengine at " + m.host).c_str(), r);
        return false;
    }
    m.connected = true;

    // GPUs DCGM supports.
    dcgm_field_eid_t gpu_ids[DCGM_MAX_NUM_DEVICES];
    int gpu_n = DCGM_MAX_NUM_DEVICES;
    r = dcgmGetEntityGroupEntities(m.handle, DCGM_FE_GPU, gpu_ids, &gpu_n, 0);
    if (r != DCGM_ST_OK) {
        error_ = dcgm_error("dcgmGetEntityGroupEntities(GPU)", r);
        return false;
    }
    for (int i = 0; i < gpu_n; ++i) m.gpu_entities.push_back({DCGM_FE_GPU, gpu_ids[i]});
    if (m.gpu_entities.empty()) {
        error_ = "DCGM reports no supported GPUs";
        return false;
    }

    // One link entity per NVLink that is up or down on each GPU; links that are unsupported or
    // disabled have no traffic to report.
    if (!m.link_fields.empty()) {
        dcgmNvLinkStatus_v5 status{};
        status.version = dcgmNvLinkStatus_version5;
        r = dcgmGetNvLinkLinkStatus(m.handle, &status);
        if (r != DCGM_ST_OK) {
            error_ = dcgm_error("dcgmGetNvLinkLinkStatus", r);
            return false;
        }
        for (unsigned g = 0; g < status.numGpus; ++g) {
            for (unsigned l = 0; l < DCGM_NVLINK_MAX_LINKS_PER_GPU; ++l) {
                const auto state = status.gpus[g].linkState[l];
                if (state != DcgmNvLinkLinkStateUp && state != DcgmNvLinkLinkStateDown) continue;
                dcgm_link_t link{};
                link.parsed.type = DCGM_FE_GPU;
                link.parsed.index = l;
                link.parsed.gpuId = status.gpus[g].entityId;
                m.link_entities.push_back({DCGM_FE_LINK, link.raw});
            }
        }
    }

    const std::string suffix = "-" + std::to_string(::getpid()) + "-" + std::to_string(m.generation);

    // A group is one entity group's worth of entities and a field group is one list of fields;
    // GPU fields and link fields need separate groups because the entity types differ.
    const auto watch = [&](const std::vector<dcgmGroupEntityPair_t>& entities, const std::vector<unsigned short>& fields,
                           const char* name, dcgmGpuGrp_t& group, bool& group_made, dcgmFieldGrp_t& field_group,
                           bool& fg_made, bool& watched) {
        if (entities.empty() || fields.empty()) return true;
        dcgmReturn_t rc = dcgmGroupCreate(m.handle, DCGM_GROUP_EMPTY, (std::string("gitm-") + name + suffix).c_str(), &group);
        if (rc != DCGM_ST_OK) {
            error_ = dcgm_error("dcgmGroupCreate", rc);
            return false;
        }
        group_made = true;
        for (const auto& e : entities) {
            rc = dcgmGroupAddEntity(m.handle, group, e.entityGroupId, e.entityId);
            if (rc != DCGM_ST_OK) {
                error_ = dcgm_error("dcgmGroupAddEntity", rc);
                return false;
            }
        }
        rc = dcgmFieldGroupCreate(m.handle, static_cast<int>(fields.size()), fields.data(),
                                  (std::string("gitm-") + name + "-fields" + suffix).c_str(), &field_group);
        if (rc != DCGM_ST_OK) {
            error_ = dcgm_error("dcgmFieldGroupCreate", rc);
            return false;
        }
        fg_made = true;
        rc = dcgmWatchFields(m.handle, group, field_group, m.update_freq_us, kMaxKeepAgeS, kMaxKeepSamples);
        if (rc != DCGM_ST_OK) {
            error_ = dcgm_error("dcgmWatchFields", rc);
            return false;
        }
        watched = true;
        return true;
    };
    if (!watch(m.gpu_entities, m.gpu_fields, "gpu", m.gpu_group, m.gpu_group_made, m.gpu_field_group, m.gpu_fg_made,
               m.gpu_watched))
        return false;
    if (!watch(m.link_entities, m.link_fields, "link", m.link_group, m.link_group_made, m.link_field_group,
               m.link_fg_made, m.link_watched))
        return false;

    // Start collecting now rather than at the host engine's next cycle.
    r = dcgmUpdateAllFields(m.handle, 1);
    if (r != DCGM_ST_OK) {
        error_ = dcgm_error("dcgmUpdateAllFields", r);
        return false;
    }

    m.gpu_values.resize(m.gpu_entities.size() * m.gpu_fields.size());
    m.link_values.resize(m.link_entities.size() * m.link_fields.size());
    for (auto& v : m.gpu_values) v.version = dcgmFieldValue_version2;
    for (auto& v : m.link_values) v.version = dcgmFieldValue_version2;
    return true;
}

bool DcgmGpuSource::read(std::vector<GpuReading>& out) {
    auto& m = *impl_;
    out.clear();

    if (!m.gpu_fields.empty()) {
        const auto r = dcgmEntitiesGetLatestValues(m.handle, m.gpu_entities.data(),
                                                   static_cast<unsigned>(m.gpu_entities.size()), m.gpu_fields.data(),
                                                   static_cast<unsigned>(m.gpu_fields.size()), 0, m.gpu_values.data());
        if (r != DCGM_ST_OK) {
            error_ = dcgm_error("dcgmEntitiesGetLatestValues(GPU)", r);
            return false;
        }
        for (const auto& v : m.gpu_values) {
            if (v.status != DCGM_ST_OK || blank(v)) continue;
            out.push_back({static_cast<int>(v.entityId), std::nullopt, v.fieldId, as_double(v)});
        }
    }

    if (!m.link_entities.empty() && !m.link_fields.empty()) {
        const auto r = dcgmEntitiesGetLatestValues(m.handle, m.link_entities.data(),
                                                   static_cast<unsigned>(m.link_entities.size()), m.link_fields.data(),
                                                   static_cast<unsigned>(m.link_fields.size()), 0, m.link_values.data());
        if (r != DCGM_ST_OK) {
            error_ = dcgm_error("dcgmEntitiesGetLatestValues(link)", r);
            return false;
        }
        for (const auto& v : m.link_values) {
            if (v.status != DCGM_ST_OK || blank(v)) continue;
            dcgm_link_t link{};
            link.raw = v.entityId;
            out.push_back({static_cast<int>(link.parsed.gpuId), static_cast<int>(link.parsed.index), v.fieldId,
                           as_double(v)});
        }
    }
    return true;
}

}  // namespace gitm

#endif  // GITM_WITH_DCGM
