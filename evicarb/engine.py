"""EviCarb decision-support engine.

Transparent prototype algorithms for evidence reconciliation, supplier provenance
graphs, counterfactual analysis, value-of-information ranking and budget selection.
No output is a certification or a determination of supplier misconduct.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from collections import defaultdict, deque
import math

SOURCE_RELIABILITY = {
    "GPS telematics": .96, "Verified GPS record": .99, "Fuel invoice": .91,
    "Audited fuel ledger": .99, "Carrier declaration": .78,
    "Signed carrier record": .98, "Manufacturer claim": .72,
    "Supplier spreadsheet": .62, "Manual field report": .58,
    "Estimated value": .35, "Field-verified measurement": .99,
}

@dataclass
class Reconciliation:
    estimate: float
    lower: float
    upper: float
    spread: float
    confidence: float
    source_count: int
    residuals: dict
    weights: dict


def _weighted_mean(values, weights):
    return sum(v*w for v, w in zip(values, weights)) / max(sum(weights), 1e-12)


def reconcile_observations(observations, confidence_z=1.96):
    obs = [o for o in observations if o.get("value") is not None and float(o["value"]) > 0]
    if not obs:
        return Reconciliation(0, 0, 0, 0, 0, 0, {}, {})
    vals = [float(o["value"]) for o in obs]
    base = []
    for o in obs:
        rel = float(o.get("reliability", SOURCE_RELIABILITY.get(o.get("source", ""), .6)))
        sd = max(float(o.get("measurement_sd", float(o["value"])*.04)), .001)
        base.append(max(rel, .05)/(sd*sd))
    weights = base[:]
    mu = _weighted_mean(vals, weights)
    for _ in range(5):
        residuals = [abs(v-mu) for v in vals]
        ordered = sorted(residuals)
        median = ordered[len(ordered)//2]
        scale = max(1.4826*median, mu*.005, .01)
        robust = [min(1.0, 1.5*scale/max(r, 1e-12)) for r in residuals]
        weights = [b*h for b, h in zip(base, robust)]
        mu = _weighted_mean(vals, weights)
    total_w = max(sum(weights), 1e-12)
    residual_map = {o["source"]: v-mu for o, v in zip(obs, vals)}
    weight_map = {o["source"]: w/total_w for o, w in zip(obs, weights)}
    measurement_var = sum((w/total_w)**2 * max(float(o.get("measurement_sd", float(o["value"])*.04)), .001)**2 for o,w in zip(obs,weights))
    disagreement_var = sum((w/total_w)*(v-mu)**2 for v,w in zip(vals,weights))
    sd_total = math.sqrt(max(measurement_var+disagreement_var, 0))
    lower, upper = max(0, mu-confidence_z*sd_total), mu+confidence_z*sd_total
    spread = (max(vals)-min(vals))/mu if mu else 0
    confidence = max(0, min(1, 1-(sd_total/max(mu,1e-9))*2))
    return Reconciliation(mu, lower, upper, spread, confidence, len(obs), residual_map, weight_map)


def emissions_kg(distance_km, tonnes, factor):
    return max(float(distance_km),0)*max(float(tonnes),0)*max(float(factor),0)


def counterfactuals(observations, tonnes, factor):
    base = reconcile_observations(observations)
    base_e = emissions_kg(base.estimate, tonnes, factor)
    rows = [{"scenario":"All evidence (robust consensus)","distance_km":base.estimate,"emissions_kg":base_e,"change_pct":0.0}]
    for i, omitted in enumerate(observations):
        remaining = observations[:i]+observations[i+1:]
        if not remaining: continue
        rec = reconcile_observations(remaining)
        e = emissions_kg(rec.estimate, tonnes, factor)
        rows.append({"scenario":f"Without {omitted['source']}","distance_km":rec.estimate,"emissions_kg":e,"change_pct":((e-base_e)/base_e*100 if base_e else 0)})
    return rows


def evidence_actions(rec, observations, tonnes, factor):
    candidates = [
        ("Request original GPS trip export",42,.38,"Validates route distance independently"),
        ("Request fuel purchase / consumption ledger",28,.27,"Cross-checks fuel-based transport estimate"),
        ("Request carrier proof-of-delivery record",18,.16,"Confirms shipment identity and route completion"),
        ("Request supplier activity log",12,.10,"Checks declared activity and reporting period"),
    ]
    half_width = max((rec.upper-rec.lower)/2, 0)
    out=[]
    for name,cost,reduction,reason in candidates:
        km=half_width*reduction
        kg=km*tonnes*factor
        out.append({"action":name,"cost":cost,"uncertainty_reduction_km":km,"estimated_emissions_uncertainty_reduction_kg":kg,"value_per_cost":kg/cost,"reason":reason})
    return sorted(out,key=lambda x:x["value_per_cost"],reverse=True)


def optimize_verification_budget(actions, budget):
    best_value,best_set=0.0,[]
    for n in range(len(actions)+1):
        for subset in combinations(actions,n):
            if sum(float(a["cost"]) for a in subset)<=budget:
                value=sum(float(a["estimated_emissions_uncertainty_reduction_kg"]) for a in subset)
                if value>best_value: best_value,best_set=value,list(subset)
    return best_set,best_value


def build_supplier_graph(shipments, corrections=None):
    """Build an actual provenance graph from records; edges are derived from IDs."""
    corrections=corrections or []
    nodes,edges=[],[]
    seen=set()
    def add_node(node_id,label,kind,meta=None):
        if node_id not in seen:
            nodes.append({"id":node_id,"label":label,"kind":kind,"meta":meta or {}}); seen.add(node_id)
    def add_edge(a,b,relation): edges.append({"source":a,"target":b,"relation":relation})
    for s in shipments:
        sid=s["shipment_id"]; mid="manufacturer:"+s["manufacturer"]; lid="logistics:"+s["supplier"]
        add_node(mid,s["manufacturer"],"Manufacturer")
        add_node(lid,s["supplier"],"Logistics provider")
        add_node("shipment:"+sid,sid,"Shipment",{"tonnes":s["tonnes"],"period":s["period"]})
        add_edge(mid,"shipment:"+sid,"declares Scope 3 activity")
        add_edge(lid,"shipment:"+sid,"transports shipment")
        # Explicit subcontractor tiers are part of the source data where present.
        previous=lid
        for tier in s.get("tiers",[]):
            tid="tier:"+tier
            add_node(tid,tier,"Subcontractor")
            add_edge(previous,tid,"subcontracts to")
            previous=tid
        add_edge(previous,"shipment:"+sid,"handles shipment")
        obs=list(s.get("observations",[]))
        for c in corrections:
            if c.get("shipment_id")==sid:
                obs.append((c["source"],c["value"],c.get("sd",3)))
        for item in obs:
            source,value,sd=item
            eid=f"evidence:{sid}:{source}"
            add_node(eid,source,"Evidence",{"value":float(value),"sd":float(sd),"shipment_id":sid})
            add_edge("shipment:"+sid,eid,"supported by")
        calc="calculation:"+sid
        add_node(calc,"CO₂e estimate","Calculation",{"shipment_id":sid})
        add_edge("shipment:"+sid,calc,"emissions calculated from")
        for item in obs:
            add_edge(f"evidence:{sid}:{item[0]}",calc,"contributes evidence to")
    return {"nodes":nodes,"edges":edges}


def graph_reconcile(shipments, corrections=None, confidence_z=1.96):
    """Reconcile every shipment represented in the provenance graph and expose graph dependencies.

    Graph structure determines entity/evidence lineage; numerical estimates use the
    robust evidence reconciler. This is not a global truth solver or proof of source validity.
    """
    corrections=corrections or []
    graph=build_supplier_graph(shipments,corrections)
    results=[]
    for s in shipments:
        obs=[{"source":a,"value":b,"measurement_sd":c,"reliability":SOURCE_RELIABILITY.get(a,.6)} for a,b,c in s.get("observations",[])]
        for c in corrections:
            if c.get("shipment_id")==s["shipment_id"]:
                obs.append({"source":c["source"],"value":c["value"],"measurement_sd":c.get("sd",3),"reliability":.99})
        rec=reconcile_observations(obs,confidence_z)
        results.append({"shipment_id":s["shipment_id"],"estimate_km":rec.estimate,"lower_km":rec.lower,"upper_km":rec.upper,"spread_pct":rec.spread*100,"emissions_kg":emissions_kg(rec.estimate,s["tonnes"],s["factor"]),"confidence_pct":rec.confidence*100,"source_count":rec.source_count,"residuals":rec.residuals,"weights":rec.weights})
    # Graph-based conflict propagation: shared supplier and manufacturer nodes link affected shipments.
    adjacency=defaultdict(set)
    for e in graph["edges"]:
        adjacency[e["source"]].add(e["target"]); adjacency[e["target"]].add(e["source"])
    shipment_dependencies={}
    for s in shipments:
        start="shipment:"+s["shipment_id"]; visited={start}; q=deque([start]); related=set()
        while q:
            cur=q.popleft()
            for nxt in adjacency[cur]:
                if nxt not in visited:
                    visited.add(nxt); q.append(nxt)
                    if nxt.startswith("shipment:") and nxt!=start: related.add(nxt.split(":",1)[1])
        shipment_dependencies[s["shipment_id"]]=sorted(related)
    return graph,results,shipment_dependencies


def graph_counterfactuals(shipments, corrections=None):
    """Source-removal counterfactuals propagated across all linked shipments."""
    base_graph,base_results,deps=graph_reconcile(shipments,corrections)
    base_total=sum(r["emissions_kg"] for r in base_results)
    sources=sorted({o[0] for s in shipments for o in s.get("observations",[])})
    scenarios=[]
    for source in sources:
        changed=[]
        for s in shipments:
            clone={**s,"observations":[o for o in s.get("observations",[]) if o[0]!=source]}
            changed.append(clone)
        _,res,_=graph_reconcile(changed,corrections)
        total=sum(r["emissions_kg"] for r in res)
        scenarios.append({"removed_source":source,"portfolio_emissions_kg":total,"change_kg":total-base_total,"change_pct":((total-base_total)/base_total*100 if base_total else 0)})
    return {"baseline_kg":base_total,"scenarios":scenarios,"dependencies":deps,"graph":base_graph}


def detect_patterns(records):
    flags=[]; by_supplier=defaultdict(list)
    for r in records: by_supplier[r["supplier"]].append(r)
    for supplier,items in by_supplier.items():
        vals=[round(float(x["reported_distance_km"]),2) for x in items]
        if len(vals)>=3 and len(set(vals))==1:
            flags.append({"supplier":supplier,"pattern":"Repeated identical distance","severity":"Review","detail":"Three or more records contain the same distance."})
        for x in items:
            rec=x.get("reconciled_distance_km",x.get("reported_distance_km",0))
            if rec and x.get("reported_distance_km",0)>rec*1.25:
                flags.append({"supplier":supplier,"pattern":"Large distance deviation","severity":"High","detail":f"Shipment {x['shipment_id']} is over 25% above reconciled estimate."})
    return flags


def optimize_graph_verification(shipments, corrections=None, budget=100):
    """Optimize verification actions over shared supplier/subcontractor graph entities.

    A shared supplier-tier audit can cover multiple connected shipments, so its
    estimated benefit aggregates affected shipment uncertainty reductions while
    charging one shared audit cost plus a small per-record handling cost.
    Benefits remain heuristic until measured verification outcomes are available.
    """
    corrections=corrections or []
    graph,results,deps=graph_reconcile(shipments,corrections)
    result_by_id={r["shipment_id"]:r for r in results}
    entity_shipments=defaultdict(set)
    for s in shipments:
        entity_shipments["logistics:"+s["supplier"]].add(s["shipment_id"])
        entity_shipments["manufacturer:"+s["manufacturer"]].add(s["shipment_id"])
        for tier in s.get("tiers",[]): entity_shipments["tier:"+tier].add(s["shipment_id"])
    action_templates=[
        ("Shared GPS route audit",42,.38,"Audit original route exports for connected shipments"),
        ("Shared fuel ledger audit",28,.27,"Cross-check fuel purchase and consumption records"),
        ("Shared carrier delivery audit",18,.16,"Verify proof-of-delivery and shipment identity"),
        ("Shared supplier activity audit",12,.10,"Review activity logs across the connected supplier scope"),
    ]
    candidates=[]
    for entity,shipment_ids in entity_shipments.items():
        if len(shipment_ids)<1: continue
        affected=[]
        for sid in shipment_ids:
            s=next(x for x in shipments if x["shipment_id"]==sid)
            obs=[{"source":a,"value":b,"measurement_sd":c,"reliability":SOURCE_RELIABILITY.get(a,.6)} for a,b,c in s.get("observations",[])]
            for corr in corrections:
                if corr.get("shipment_id")==sid: obs.append({"source":corr["source"],"value":corr["value"],"measurement_sd":corr.get("sd",3),"reliability":.99})
            rec=reconcile_observations(obs)
            affected.append((s,rec))
        for name,base_cost,fraction,reason in action_templates:
            cost=base_cost+max(0,len(affected)-1)*4
            benefit=0.0
            for s,rec in affected:
                km=max((rec.upper-rec.lower)/2,0)*fraction
                benefit+=km*s["tonnes"]*s["factor"]
            candidates.append({"action":name,"entity":entity,"affected_shipments":sorted(shipment_ids),"coverage_count":len(shipment_ids),"cost":cost,"estimated_benefit_kg":benefit,"value_per_cost":benefit/max(cost,1),"reason":reason})
    # Exact integer-cost 0/1 knapsack dynamic program. Candidate benefits are
    # additive estimates; overlapping supplier scopes are disclosed in the UI.
    cap=max(0,int(budget))
    dp=[0.0]*(cap+1); take=[[False]*(cap+1) for _ in range(len(candidates))]
    for i,item in enumerate(candidates):
        cost=int(math.ceil(item["cost"]))
        value=float(item["estimated_benefit_kg"])
        for b in range(cap,cost-1,-1):
            candidate_value=dp[b-cost]+value
            if candidate_value>dp[b]:
                dp[b]=candidate_value; take[i][b]=True
    b=cap; selected=[]
    for i in range(len(candidates)-1,-1,-1):
        if take[i][b]:
            selected.append(candidates[i]); b-=int(math.ceil(candidates[i]["cost"]))
    selected.reverse()
    return {"candidates":sorted(candidates,key=lambda x:x["value_per_cost"],reverse=True),"selected":selected,"estimated_benefit_kg":dp[cap],"budget":budget,"graph":graph}


def feedback_pattern_scores(feedback_rows):
    """Bayesian-smoothed review signal from human-confirmed/dismissed flags.

    Beta(1,1) prior prevents tiny sample counts from producing extreme scores.
    This is a transparent feedback-adaptive indicator, not a trained classifier.
    """
    grouped=defaultdict(lambda:{"confirmed":0,"dismissed":0})
    for row in feedback_rows:
        key=(row.get("supplier") or "Unknown",row.get("pattern") or "Unspecified")
        if int(row.get("confirmed",0)): grouped[key]["confirmed"]+=1
        else: grouped[key]["dismissed"]+=1
    out=[]
    for (supplier,pattern),counts in grouped.items():
        a=1+counts["confirmed"]; b=1+counts["dismissed"]
        out.append({"supplier":supplier,"pattern":pattern,"confirmed_reviews":counts["confirmed"],"dismissed_reviews":counts["dismissed"],"posterior_review_probability":a/(a+b)})
    return sorted(out,key=lambda x:x["posterior_review_probability"],reverse=True)


# ---------------------------------------------------------------------------
# Research extensions: global graph-constrained reconciliation, supervised
# feedback model, and semantic document field extraction.
# ---------------------------------------------------------------------------
def global_network_reconcile(shipments, corrections=None, supplier_constraints=None, confidence_z=1.96):
    """Solve shipment distances jointly using evidence and optional supplier totals.

    Variables are shipment distances x_s >= 0. The objective is weighted least
    squares over all shipment evidence plus optional supplier-level aggregate
    constraints. A supplier constraint has {supplier, shipment_ids, total_km,
    sd_km}. This is a transparent constrained network model; it does not infer
    physical truth when the inputs/constraints are wrong.
    """
    import numpy as np
    from scipy.optimize import lsq_linear

    corrections = corrections or []
    supplier_constraints = supplier_constraints or []
    ids = [s["shipment_id"] for s in shipments]
    if not ids:
        return {"results": [], "objective": 0.0, "constraints_used": 0, "solver": "scipy.optimize.lsq_linear"}
    index = {sid:i for i,sid in enumerate(ids)}
    rows, targets, labels = [], [], []
    for s in shipments:
        i=index[s["shipment_id"]]
        obs=[{"source":a,"value":b,"measurement_sd":c,"reliability":SOURCE_RELIABILITY.get(a,.6)} for a,b,c in s.get("observations",[])]
        obs += [{"source":c["source"],"value":c["value"],"measurement_sd":c.get("sd",3),"reliability":.99} for c in corrections if c.get("shipment_id")==s["shipment_id"]]
        if not obs and s.get("reported_distance_km"):
            obs=[{"source":"Supplier spreadsheet","value":s["reported_distance_km"],"measurement_sd":max(float(s["reported_distance_km"])*.08,1),"reliability":.62}]
        for o in obs:
            sd=max(float(o.get("measurement_sd",max(float(o["value"])*.04,1))),.001)
            rel=max(float(o.get("reliability",SOURCE_RELIABILITY.get(o.get("source",""),.6))),.05)
            row=np.zeros(len(ids)); row[i]=math.sqrt(rel)/sd
            rows.append(row); targets.append(float(o["value"])*math.sqrt(rel)/sd)
            labels.append({"shipment_id":s["shipment_id"],"source":o["source"],"kind":"evidence"})
    used_constraints=0
    for c in supplier_constraints:
        valid=[sid for sid in c.get("shipment_ids",[]) if sid in index]
        if not valid or c.get("total_km") is None: continue
        sd=max(float(c.get("sd_km",10)),.001)
        row=np.zeros(len(ids))
        for sid in valid: row[index[sid]]=1.0/sd
        rows.append(row); targets.append(float(c["total_km"])/sd)
        labels.append({"supplier":c.get("supplier","Unknown"),"kind":"supplier_aggregate","shipment_ids":valid})
        used_constraints += 1
    if not rows:
        return {"results":[],"objective":0.0,"constraints_used":used_constraints,"solver":"scipy.optimize.lsq_linear","warning":"No usable evidence"}
    A=np.vstack(rows); b=np.asarray(targets,dtype=float)
    solved=lsq_linear(A,b,bounds=(np.zeros(len(ids)),np.full(len(ids),np.inf)),lsmr_tol="auto")
    estimates=solved.x
    residuals=A@estimates-b
    results=[]
    for s in shipments:
        i=index[s["shipment_id"]]
        local=[o for o in rows if True]
        contributing=[j for j,l in enumerate(labels) if l.get("shipment_id")==s["shipment_id"]]
        local_res=[float(residuals[j]) for j in contributing]
        sd_est=max(float(np.std(local_res)) if len(local_res)>1 else float(s.get("reported_distance_km",estimates[i]))*.02, .01)
        x=float(estimates[i])
        results.append({"shipment_id":s["shipment_id"],"global_distance_km":x,"lower_km":max(0,x-confidence_z*sd_est),"upper_km":x+confidence_z*sd_est,"emissions_kg":emissions_kg(x,s["tonnes"],s["factor"]),"local_weighted_residuals":local_res})
    return {"results":results,"objective":float(np.sum(residuals**2)),"constraints_used":used_constraints,"solver":"scipy.optimize.lsq_linear","success":bool(solved.success),"message":solved.message,"constraint_labels":labels}


def train_feedback_error_model(records, feedback_rows, min_samples=8):
    """Train a supervised review classifier from human-labelled feedback.

    One labelled feedback event becomes one training example, enriched with
    supplier-level context computed from the current portfolio. This avoids
    multiplying a single human label across every record from that supplier.
    The model is withheld until enough labels and both classes exist.
    """
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.pipeline import Pipeline
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        import numpy as np
    except ImportError:
        return {"trained":False,"reason":"Install scikit-learn to train the feedback model."}
    by_supplier=defaultdict(list)
    for r in records:
        by_supplier[r.get("supplier") or "Unknown"].append(r)
    examples=[]; labels=[]
    for fb in feedback_rows:
        supplier=fb.get("supplier") or "Unknown"
        pattern=fb.get("pattern") or "Unspecified"
        matches=by_supplier.get(supplier,[])
        if not matches: continue
        deviations=[]; evidence_counts=[]; tonnage=[]
        for r in matches:
            reported=float(r.get("reported_distance_km",0) or 0)
            reconciled=float(r.get("reconciled_distance_km",reported) or reported)
            deviations.append(abs(reported-reconciled)/max(reconciled,1e-9))
            evidence_counts.append(float(r.get("evidence_count",0) or 0))
            tonnage.append(float(r.get("tonnes",0) or 0))
        examples.append({"pattern":pattern,"supplier":supplier,"supplier_record_count":len(matches),"mean_relative_deviation":float(np.mean(deviations)),"max_relative_deviation":float(np.max(deviations)),"mean_tonnes":float(np.mean(tonnage)),"mean_evidence_count":float(np.mean(evidence_counts))})
        labels.append(int(fb.get("confirmed",0)))
    if len(labels)<min_samples or len(set(labels))<2:
        return {"trained":False,"samples":len(labels),"classes":sorted(set(labels)),"reason":f"Need at least {min_samples} matched labelled feedback events and both review classes. Current: {len(labels)} examples."}
    model=Pipeline([("features",DictVectorizer(sparse=False)),("classifier",RandomForestClassifier(n_estimators=160,max_depth=5,min_samples_leaf=2,class_weight="balanced",random_state=42))])
    model.fit(examples,labels)
    class_counts={c:labels.count(c) for c in set(labels)}
    folds=min(5,min(class_counts.values()))
    scores=None
    if folds>=2:
        scores=cross_val_score(model,examples,labels,cv=StratifiedKFold(n_splits=folds,shuffle=True,random_state=42),scoring="f1")
    probabilities=model.predict_proba(examples)[:,list(model.classes_).index(1)]
    return {"trained":True,"model":model,"samples":len(labels),"positive":sum(labels),"negative":len(labels)-sum(labels),"cv_f1_mean":float(np.mean(scores)) if scores is not None else None,"training_review_probabilities":probabilities.tolist(),"warning":"Small feedback datasets can overfit. Scores are review-prioritization aids, not fraud probabilities or determinations."}


def extract_semantic_pdf_fields(page_texts):
    """Extract candidate shipment fields from PDF page text with provenance.

    Regex/label-based semantic mapping is intentionally conservative. It returns
    candidates and page/snippet provenance; a human must approve before import.
    """
    import re
    patterns={
        "shipment_id":r"(?:shipment|consignment|tracking)\s*(?:id|no\.?|number|#)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9_-]{2,})",
        "supplier":r"(?:carrier|logistics provider|supplier|transport provider)\s*[:#-]\s*([^\n,;]{2,80})",
        "manufacturer":r"(?:manufacturer|shipper|customer)\s*[:#-]\s*([^\n,;]{2,80})",
        "reported_distance_km":r"(?:distance|route distance|travelled distance)\s*[:#-]?\s*([0-9][0-9,]*(?:\.\d+)?)\s*(?:km|kilomet(?:er|re)s?)",
        "tonnes":r"(?:shipment weight|cargo weight|weight|mass)\s*[:#-]?\s*([0-9][0-9,]*(?:\.\d+)?)\s*(?:t|tonnes?|metric tons?)",
        "factor":r"(?:emission factor|emissions factor)\s*[:#-]?\s*([0-9]+(?:\.\d+)?)",
        "gps_telematics_km":r"(?:gps distance|telematics distance)\s*[:#-]?\s*([0-9][0-9,]*(?:\.\d+)?)\s*(?:km|kilomet(?:er|re)s?)",
        "fuel_invoice_km":r"(?:invoice distance|fuel-record distance)\s*[:#-]?\s*([0-9][0-9,]*(?:\.\d+)?)\s*(?:km|kilomet(?:er|re)s?)",
    }
    extracted={}; provenance=[]
    for page_no,text in enumerate(page_texts,1):
        if not text: continue
        for field,pattern in patterns.items():
            match=re.search(pattern,text,re.I)
            if match and field not in extracted:
                raw=match.group(1).strip()
                value=float(raw.replace(",","")) if field in {"reported_distance_km","tonnes","factor","gps_telematics_km","fuel_invoice_km"} else raw
                extracted[field]=value
                start=max(0,match.start()-70); end=min(len(text),match.end()+90)
                provenance.append({"field":field,"value":value,"page":page_no,"snippet":re.sub(r"\s+"," ",text[start:end]).strip(),"method":"label-pattern extraction"})
    required=["shipment_id","supplier","manufacturer","reported_distance_km","tonnes"]
    missing=[f for f in required if f not in extracted]
    return {"fields":extracted,"provenance":provenance,"missing_required":missing,"ready_for_review":not missing,"warning":"Candidate extraction only. Confirm each field against the original PDF before importing; scanned PDFs require OCR and are not handled by text extraction."}
