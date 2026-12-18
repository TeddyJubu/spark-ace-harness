"""Real released head weights and original synthetic numerical fixtures; no base model."""
from pathlib import Path
import json
import os
import pytest


def read_trusted_tensor_fixture(path, torch):
    # Test-only independent reader for the fixed, hash-registered synthetic fixtures.
    # Production model loading continues to require the pinned safetensors library.
    import math
    blob=path.read_bytes();size=int.from_bytes(blob[:8],'little')
    header=json.loads(blob[8:8+size]);result={}
    dtypes={'F32':torch.float32,'BF16':torch.bfloat16,'F16':torch.float16,'F64':torch.float64,
            'I64':torch.int64,'I32':torch.int32,'BOOL':torch.bool}
    for name,item in header.items():
        if name=='__metadata__':continue
        a,b=item['data_offsets'];dtype=dtypes[item['dtype']]
        assert b-a==math.prod(item['shape'])*torch.empty((),dtype=dtype).element_size()
        result[name]=torch.frombuffer(bytearray(blob[8+size+a:8+size+b]),dtype=dtype).clone().reshape(item['shape'])
    return result


def test_released_head_matches_original_reference_and_decode():
    package = os.environ.get('SPARKACE_PRIVACY_MODEL_PACKAGE')
    if not package:
        pytest.skip('set SPARKACE_PRIVACY_MODEL_PACKAGE to the external released model package')
    torch = pytest.importorskip('torch')
    from privacy_inference.runtime.head import create_head
    root = Path(__file__).resolve().parents[1]
    meta = json.loads((root / 'tests/fixtures/head_reference.json').read_text('utf8'))
    fixture = read_trusted_tensor_fixture(root / 'tests/fixtures/head_reference.safetensors',torch)
    torch.set_num_threads(1)
    head = create_head(meta['head_config']).eval()
    head.load_state_dict(read_trusted_tensor_fixture(Path(package).expanduser() / 'entity_head.safetensors',torch), strict=True)
    with torch.inference_mode(): output = head(fixture['features'])
    torch.testing.assert_close(output['spans'], fixture['reference_logits'], rtol=1e-6, atol=1e-5)
    assert head.decode(output, threshold=0) == [tuple(x) for x in meta['reference_decoded']]


def test_character_features_keep_bfloat16_roundtrip():
    torch = pytest.importorskip('torch')
    from privacy_inference.runtime.features import pool_characters
    torch.set_num_threads(1)
    record = dict(n=2,token_index=[0,1,1],char_index=[0,0,1],hits=[2,1],
                  relative=[[1.,1.,0.,1.],[1.,0.,0.,.5],[0.,1.,1.,.5]])
    hidden = torch.stack([torch.full((2048,),2.),torch.full((2048,),4.)])
    expected = torch.cat((torch.stack([torch.full((2048,),3.),torch.full((2048,),4.)]),
                          torch.tensor([[1.,.5,0.,.75],[0.,1.,1.,.5]])),1).bfloat16().float()
    assert torch.equal(pool_characters(hidden,record),expected)


def test_shared_splitter_matches_frozen_gateway_reference():
    from privacy_inference.chunks import iter_chunks
    import hashlib
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / 'tests/fixtures/chunk_reference.json').read_text('utf8'))
    for row in data['cases']:
        observed = [dict(start=a,characters=len(b),sha256=hashlib.sha256(b.encode()).hexdigest())
                    for a,b in iter_chunks(row['text'],row['max_chars'],row['overlap'])]
        assert observed == row['expected'],row['name']


def test_cpu_adapter_loading_does_not_reinfer_auto_offload(tmp_path,monkeypatch):
    """Regression for PEFT redispatching an already resident CPU model to disk."""
    pytest.importorskip('torch')
    import sys
    import types
    from privacy_inference.runtime import model as runtime
    pair=tmp_path/'synthetic-package'
    for name in ('adapter/adapter_model.safetensors', 'adapter/adapter_config.json',
                 'entity_head.safetensors', 'head_config.json', 'system_prompt.txt'):
        path=pair/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('{}',encoding='utf8')
    base_path=tmp_path/'base';base_path.mkdir()
    class Model:
        config=types.SimpleNamespace(hidden_size=2048,use_cache=True)
        def eval(self):return self
        def requires_grad_(self,value):return self
    class Head:
        def to(self,**kwargs):return self
        def load_state_dict(self,state,strict):pass
        def eval(self):return self
        def requires_grad_(self,value):return self
    def load_adapter(base,path,**kwargs):
        assert kwargs.get('device_map')=={'':'cpu'}, 'PEFT would auto-offload the resident CPU model'
        return base
    fake_peft=types.ModuleType('peft')
    fake_peft.PeftModel=types.SimpleNamespace(from_pretrained=load_adapter)
    fake_transformers=types.ModuleType('transformers')
    fake_transformers.AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a,**k:Model())
    fake_transformers.AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a,**k:types.SimpleNamespace(is_fast=True))
    fake_safetensors=types.ModuleType('safetensors.torch');fake_safetensors.load_file=lambda *a,**k:{}
    monkeypatch.setitem(sys.modules,'peft',fake_peft)
    monkeypatch.setitem(sys.modules,'transformers',fake_transformers)
    monkeypatch.setitem(sys.modules,'safetensors.torch',fake_safetensors)
    monkeypatch.setattr(runtime,'validate_base_assets',lambda *a,**k:{})
    monkeypatch.setattr(runtime,'load_manifest',lambda *a,**k:dict(threshold=0.0,prompt_normalized_sha256='stubbed'))
    monkeypatch.setattr(runtime,'load_prompt',lambda *a,**k:'synthetic prompt')
    monkeypatch.setattr(runtime,'patch_private_sdpa',lambda model:None)
    monkeypatch.setattr(runtime,'create_head',lambda config:Head())
    model=runtime.SensitiveEntityModel(base_path,weights_dir=pair,device='cpu')
    model.close()
