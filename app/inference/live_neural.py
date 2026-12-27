"""Actual final-weight activations, using the same graph contract as recorded views."""
from inference.electrode import VALUE_FIELDS,VALUE_LABEL,TARGETS,TARGET_LABEL,FIELDS
from inference.life import BIN_LABEL
from inference.survival import HORIZON_LABEL

def graph(version,stamp,topology,labels,values,weights,sensors,features,tasks,recurrent=False,heads=None):
    names=['特征输入','分段风险'] if len(values)==2 else ['序列输入','GRU 隐状态','末期风险']
    layers=[dict(name=names[i],units=len(v),total_units=len(v),unit_indices=list(range(len(v))),labels=labels[i]) for i,v in enumerate(values)]
    return dict(model_type='neural_network',real_neuron_activations_available=True,recurrent=recurrent,
        input_parameter_count=sensors,input_feature_count=features,tasks=tasks,topology=topology,heads=heads or [],sample_id=stamp,
        prediction_id=f'{version}:live:{stamp}',graph=dict(layers=layers,connections=[{'from':i,'to':i+1,'weights':w.tolist()} for i,w in enumerate(weights)]),
        activation_layers=[dict(name=names[i],values=v.tolist()) for i,v in enumerate(values)])

def electrode_payload(bundle,stamp,encoded,hidden,heads,alarm):
    size=len(hidden)
    shown=[dict(task=k,label=TARGET_LABEL[k],raw=float(v),score=float(v),unit='score',threshold=bundle.threshold if i==bundle.head_index else None,alarm=bool(i==bundle.head_index and alarm)) for i,(k,v) in enumerate(zip(TARGETS,heads))]
    result=graph(bundle.version,stamp,'recurrent_last_step',[[VALUE_LABEL[k] for k in VALUE_FIELDS],[str(k+1) for k in range(size)],[TARGET_LABEL[k] for k in TARGETS]],
        [encoded[-1,:13],hidden,heads],[bundle.weights['weight_ih'][2*size:,:13],bundle.weights['head_weight']],len(FIELDS),27,list(TARGETS),True,shown)
    result['graph']['layers'][0]['total_units']=27
    return result

def life_payload(bundle,model,stamp,z,hazard):
    return graph(bundle.version,stamp,'hazard_layer',[list(bundle.features),list(BIN_LABEL)],[z,hazard],[model['weight']],int(bundle.manifest['sensors']),len(z),['life'])

def gru_payload(bundle,model,stamp,hidden,curve):
    seed=model['net']['seeds'][0];size=seed['gru.weight_hh_l0'].shape[1]
    return graph(bundle.version,stamp,'recurrent_plus_features',[[f'GRU {j+1}' for j in range(size)]+list(bundle.features),list(HORIZON_LABEL)],
        [hidden,curve],[seed['head.weight'][:-1]],int(bundle.manifest['sensors']),len(hidden),['life'],True)
