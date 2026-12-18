#include "llama.h"
#include "llama-model.h"
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

struct Context {
    llama_context* ctx=nullptr;
    int projections=0, reused=0;
    std::vector<int> prefix_ids;
    std::vector<float> prefix_hidden;
};

static bool inspect(ggml_tensor* tensor,bool ask,void* data) {
    if(ask && std::strcmp(ggml_get_name(tensor),"result_output")==0)static_cast<Context*>(data)->projections++;
    return !ask;
}

static void initialize_backends() {
    static std::once_flag initialized;
    std::call_once(initialized, [] { llama_backend_init(); });
}

static bool is_gpu(ggml_backend_dev_t device) {
    if (!device) return false;
    const auto type = ggml_backend_dev_type(device);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static const char* device_type(ggml_backend_dev_t device) {
    if (!device) return "unknown";
    switch (ggml_backend_dev_type(device)) {
        case GGML_BACKEND_DEVICE_TYPE_CPU: return "cpu";
        case GGML_BACKEND_DEVICE_TYPE_GPU: return "gpu";
        case GGML_BACKEND_DEVICE_TYPE_IGPU: return "igpu";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "accelerator";
        case GGML_BACKEND_DEVICE_TYPE_META: return "meta";
    }
    return "unknown";
}

static std::string json_string(const char* value) {
    std::string out = "\"";
    for (const auto* p = reinterpret_cast<const unsigned char*>(value ? value : ""); *p; ++p) {
        if (*p == '"' || *p == '\\') out += '\\';
        if (*p < 32) {
            constexpr char hex[] = "0123456789abcdef";
            out += "\\u00";
            out += hex[*p >> 4];
            out += hex[*p & 15];
        } else {
            out += static_cast<char>(*p);
        }
    }
    return out + '"';
}

API const char* jev_devices_json() {
    try {
        initialize_backends();
        static thread_local std::string result;
        result = "[";
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            const auto device = ggml_backend_dev_get(i);
            if (i) result += ',';
            result += "{\"name\":" + json_string(ggml_backend_dev_name(device))
                      + ",\"description\":" + json_string(ggml_backend_dev_description(device))
                      + ",\"type\":" + json_string(device_type(device)) + "}";
        }
        result += "]";
        return result.c_str();
    } catch (...) {
        return nullptr;
    }
}

static ggml_backend_dev_t best_gpu() {
    ggml_backend_dev_t best = nullptr;
    size_t best_free = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto device = ggml_backend_dev_get(i);
        if (!is_gpu(device)) continue;
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(device, &free, &total);
        if (!best || free > best_free) {
            best = device;
            best_free = free;
        }
    }
    return best;
}

API void* jev_model_on_device(const char* path, const char* requested, int layers) {
    if (!path || !path[0] || layers < 0 || layers > 29) return nullptr;
    try {
        initialize_backends();
        auto params = llama_model_default_params();
        ggml_backend_dev_t selected[] = {nullptr, nullptr};
        if (requested && requested[0] && std::strcmp(requested, "cpu") != 0) {
            if (std::strcmp(requested, "auto") == 0) {
                if (layers > 0) selected[0] = best_gpu();
            } else {
                const auto device = ggml_backend_dev_by_name(requested);
                if (!device) return nullptr;
                if (is_gpu(device)) selected[0] = device;
                else if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) return nullptr;
            }
        }
        params.devices = selected;
        params.n_gpu_layers = selected[0] ? layers : 0;
        params.split_mode = LLAMA_SPLIT_MODE_NONE;
        params.main_gpu = 0;
        return llama_model_load_from_file(path, params);
    } catch (...) {
        return nullptr;
    }
}

API void* jev_model(const char* path) {return jev_model_on_device(path, "cpu", 0);}

struct Placement {
    ggml_backend_dev_t device = nullptr;
    int gpu_layers = 0;
};

static Placement model_placement(const llama_model& model) {
    Placement placement;
    for (const auto& layer : model.layers) {
        const auto* weight = layer.wo;
        if (!weight || !weight->buffer) continue;
        const auto type = ggml_backend_buffer_get_type(weight->buffer);
        const auto device = ggml_backend_buft_get_device(type);
        if (is_gpu(device)) {
            placement.device = device;
            ++placement.gpu_layers;
        }
    }
    if (!placement.device) placement.device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return placement;
}

API const char* jev_model_placement_json(void* value) {
    if (!value) return nullptr;
    try {
        static thread_local std::string result;
        const auto& model = *static_cast<llama_model*>(value);
        const auto placement = model_placement(model);
        const char* name = placement.device ? ggml_backend_dev_name(placement.device) : "";
        result = "{\"device\":" + json_string(name) + ",\"type\":" + json_string(device_type(placement.device))
                 + ",\"gpu_layers\":" + std::to_string(placement.gpu_layers)
                 + ",\"total_layers\":" + std::to_string(model.layers.size()) + "}";
        return result.c_str();
    } catch (...) {
        return nullptr;
    }
}
API void jev_model_free(void* m) {llama_model_free(static_cast<llama_model*>(m));}
API void* jev_adapter(void* m,const char* path) {return llama_adapter_lora_init(static_cast<llama_model*>(m),path);}
API void jev_adapter_free(void* adapter) {llama_adapter_lora_free(static_cast<llama_adapter_lora*>(adapter));}
API int jev_runtime_abi() {return 2;}
API void* jev_context(void* m,int features,int threads,int tokens,void* adapter) {
    if(!m || !features || llama_model_n_embd(static_cast<llama_model*>(m))!=2048)return nullptr;
    auto* c=new Context;auto p=llama_context_default_params();
    p.n_ctx=tokens;p.n_batch=tokens;p.n_ubatch=128;p.n_threads=threads;p.n_threads_batch=threads;
    p.embeddings=true;p.pooling_type=LLAMA_POOLING_TYPE_NONE;p.attention_type=LLAMA_ATTENTION_TYPE_CAUSAL;
    const auto placement = model_placement(*static_cast<llama_model*>(m));
    const bool gpu = placement.gpu_layers > 0;
    p.offload_kqv=gpu;p.op_offload=gpu;p.type_k=GGML_TYPE_F32;p.type_v=GGML_TYPE_F32;
    p.swa_full=true;p.cb_eval=inspect;p.cb_eval_user_data=c;
    c->ctx=llama_init_from_model(static_cast<llama_model*>(m),p);
    if(!c->ctx) {delete c;return nullptr;}
    if(adapter) {
        auto* a=static_cast<llama_adapter_lora*>(adapter);float scale=1.0f;
        if(llama_set_adapters_lora(c->ctx,&a,1,&scale)!=0) {llama_free(c->ctx);delete c;return nullptr;}
    }
    return c;
}
API void jev_context_free(void* value) {auto* c=static_cast<Context*>(value);llama_free(c->ctx);delete c;}
API int jev_tokenize(void* m,const char* text,int bytes,int special,int* ids,int capacity) {
    return llama_tokenize(llama_model_get_vocab(static_cast<llama_model*>(m)),text,bytes,ids,capacity,false,special!=0);
}

static int evaluate(Context* c,const int* ids,int count,float* output,int capacity,int keep) {
    if(!c || !ids || !output || count<=0 || capacity<count*2048)return -10;
    if(keep<0 || keep>=count || keep%128)return -11;
    bool reuse=keep>0 && int(c->prefix_ids.size())==keep && std::equal(c->prefix_ids.begin(),c->prefix_ids.end(),ids);
    auto memory=llama_get_memory(c->ctx);c->projections=0;c->reused=0;
    if(reuse) {
        if(!llama_memory_seq_rm(memory,0,keep,-1))reuse=false;
    }
    int start=reuse?keep:0;
    if(!reuse)llama_memory_clear(memory,true);
    if(reuse)std::copy(c->prefix_hidden.begin(),c->prefix_hidden.end(),output);
    const int tail=count-start;
    auto batch=llama_batch_get_one(const_cast<llama_token*>(ids+start),tail);
    std::vector<int8_t> all(tail,1);batch.logits=all.data();
    if(llama_decode(c->ctx,batch)!=0) {
        llama_memory_clear(memory,true);
        c->prefix_ids.clear();c->prefix_hidden.clear();
        return -12;
    }
    for(int i=0;i<tail;++i) {
        const float* hidden=llama_get_embeddings_ith(c->ctx,i);
        if(!hidden) {
            llama_memory_clear(memory,true);
            c->prefix_ids.clear();c->prefix_hidden.clear();
            return -13;
        }
        std::copy(hidden,hidden+2048,output+size_t(start+i)*2048);
    }
    // Remove the request suffix from the active sequence immediately after
    // copying its hidden states. Keep only the fixed prefix across calls.
    const bool retained_prefix=keep && llama_memory_seq_rm(memory,0,keep,-1);
    if(retained_prefix && !reuse) {
        c->prefix_ids.assign(ids,ids+keep);c->prefix_hidden.assign(output,output+size_t(keep)*2048);
    } else if(!retained_prefix) {
        llama_memory_clear(memory,true);
        c->prefix_ids.clear();c->prefix_hidden.clear();
    }
    c->reused=start;return count*2048;
}
API int jev_evaluate(void* value,const int* ids,int count,float* output,int capacity) {
    return evaluate(static_cast<Context*>(value),ids,count,output,capacity,0);
}
API int jev_evaluate_cached(void* value,const int* ids,int count,float* output,int capacity,int keep) {
    return evaluate(static_cast<Context*>(value),ids,count,output,capacity,keep);
}
API int jev_projections(void* value) {return static_cast<Context*>(value)->projections;}
API int jev_cached_tokens(void* value) {return static_cast<Context*>(value)->reused;}
