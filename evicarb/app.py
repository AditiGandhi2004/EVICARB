from __future__ import annotations
import io, json, math
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from engine import (SOURCE_RELIABILITY,reconcile_observations,emissions_kg,counterfactuals,
                    evidence_actions,optimize_verification_budget,detect_patterns,
                    graph_reconcile,graph_counterfactuals,optimize_graph_verification,feedback_pattern_scores,
                    global_network_reconcile,train_feedback_error_model,extract_semantic_pdf_fields)
import database as db

st.set_page_config(page_title="EviCarb | Carbon Evidence Intelligence",page_icon="🌿",layout="wide",initial_sidebar_state="expanded")
db.init_db()

# ---------- Design system ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--ink:#172b24;--muted:#718078;--green:#1e6348;--line:#e4ebe6;--surface:#fff;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:#f4f7f4}.block-container{max-width:1520px;padding-top:1.3rem;padding-bottom:3rem}
h1,h2,h3{font-family:'Manrope',sans-serif;letter-spacing:-.035em;color:#172b24}
.hero{background:linear-gradient(115deg,#102d25 0%,#1d5942 58%,#548568 100%);padding:28px 32px;border-radius:22px;color:#f5fff8;margin-bottom:20px;box-shadow:0 12px 34px #193f2b18}
.hero h1{color:white;font-size:2.25rem;margin:0}.hero p{color:#d7ebdf;margin:5px 0 0;font-size:1rem}.eyebrow{color:#a9d9bd;text-transform:uppercase;letter-spacing:.16em;font-size:.68rem;font-weight:700;margin-bottom:8px}
.metric{background:white;border:1px solid var(--line);border-radius:16px;padding:17px 18px;min-height:116px;box-shadow:0 4px 16px #1b49300a}.metric-label{font-size:.76rem;color:#718078;font-weight:700}.metric-value{font-family:Manrope,sans-serif;font-size:1.75rem;font-weight:800;color:#1c4c37;margin-top:7px}.metric-foot{font-size:.72rem;color:#839087;margin-top:2px}
.panel{background:#fff;border:1px solid var(--line);border-radius:17px;padding:18px 20px}.section-kicker{font-size:.72rem;letter-spacing:.13em;text-transform:uppercase;color:#668272;font-weight:800}
div[data-testid="stTabs"] button{font-weight:700}.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:650}.stButton>button[kind="primary"]{background:#1e6348;border-color:#1e6348}
[data-testid="stSidebar"]{background:#edf3ee}.stCaption{color:#78867e}
div[data-testid="stMetric"]{background:white;border:1px solid #e4ebe6;padding:13px 15px;border-radius:14px}
</style>""",unsafe_allow_html=True)

DEMO=[
 {"shipment_id":"SH-1042","supplier":"GreenRoute Logistics","manufacturer":"Northstar Foods","period":"2026-Q3","reported_distance_km":520,"tonnes":18.0,"factor":.105,"tiers":["RapidHaul Subcontracting"],"observations":[("Manufacturer claim",520,26),("Fuel invoice",478,14),("GPS telematics",491,7),("Carrier declaration",505,22)]},
 {"shipment_id":"SH-1043","supplier":"GreenRoute Logistics","manufacturer":"Northstar Foods","period":"2026-Q3","reported_distance_km":505,"tonnes":12.5,"factor":.105,"tiers":["RapidHaul Subcontracting"],"observations":[("Manufacturer claim",505,25),("Fuel invoice",462,14),("GPS telematics",470,7),("Carrier declaration",498,22)]},
 {"shipment_id":"SH-1044","supplier":"Apex Freight Co.","manufacturer":"TerraHome Goods","period":"2026-Q3","reported_distance_km":390,"tonnes":24.0,"factor":.088,"tiers":["BlueLane Regional Carrier","Apex Fleet Services"],"observations":[("Manufacturer claim",390,20),("Fuel invoice",405,13),("GPS telematics",398,7),("Carrier declaration",392,18)]},
 {"shipment_id":"SH-1045","supplier":"Apex Freight Co.","manufacturer":"TerraHome Goods","period":"2026-Q3","reported_distance_km":410,"tonnes":9.0,"factor":.088,"tiers":["BlueLane Regional Carrier"],"observations":[("Manufacturer claim",410,21),("Fuel invoice",408,12),("Supplier spreadsheet",410,25)]},
 {"shipment_id":"SH-1046","supplier":"SunPath Transport","manufacturer":"EverField Retail","period":"2026-Q3","reported_distance_km":680,"tonnes":15.0,"factor":.112,"tiers":["EcoMiles Fleet Partner"],"observations":[("Manufacturer claim",680,34),("Fuel invoice",612,16),("GPS telematics",625,8),("Carrier declaration",650,24)]},
]

# Persist data source and corrections across app sessions.
if "shipments" not in st.session_state:
    saved_shipments=db.load_shipments()
    st.session_state.shipments=saved_shipments if saved_shipments else DEMO.copy()
if "selected_shipment" not in st.session_state: st.session_state.selected_shipment=DEMO[0]["shipment_id"]
corrections=db.get_corrections()


def normalize_upload(frame):
    required={"shipment_id","supplier","manufacturer","reported_distance_km","tonnes"}
    missing=required-set(frame.columns)
    if missing: raise ValueError("Missing required columns: "+", ".join(sorted(missing)))
    out=[]
    for _,r in frame.iterrows():
        factor=float(r.get("factor",r.get("emission_factor_kg_co2e_per_tonne_km",.1)))
        obs=[]
        # Optional evidence columns use source_value and source_sd pairs.
        for source in SOURCE_RELIABILITY:
            col=source.lower().replace(" ","_")+"_km"
            if col in frame.columns and pd.notna(r.get(col)):
                sdcol=source.lower().replace(" ","_")+"_sd_km"
                sd=float(r.get(sdcol, max(float(r[col])*.04,.1))) if sdcol in frame.columns and pd.notna(r.get(sdcol)) else max(float(r[col])*.04,.1)
                obs.append((source,float(r[col]),sd))
        if not obs:
            obs=[("Supplier spreadsheet",float(r["reported_distance_km"]),max(float(r["reported_distance_km"])*.06,.1))]
        tiers=[]
        if "subcontractors" in frame.columns and pd.notna(r.get("subcontractors")):
            tiers=[x.strip() for x in str(r["subcontractors"]).split(">") if x.strip()]
        out.append({"shipment_id":str(r["shipment_id"]),"supplier":str(r["supplier"]),"manufacturer":str(r["manufacturer"]),"period":str(r.get("period","Unspecified")),"reported_distance_km":float(r["reported_distance_km"]),"tonnes":float(r["tonnes"]),"factor":factor,"tiers":tiers,"observations":obs})
    return out


def compute(rows,corrections,z):
    results=[]
    for s in rows:
        obs=[{"source":a,"value":b,"measurement_sd":c,"reliability":SOURCE_RELIABILITY.get(a,.6)} for a,b,c in s["observations"]]
        for c in corrections:
            if c["shipment_id"]==s["shipment_id"]:
                obs.append({"source":c["source"],"value":c["value"],"measurement_sd":c["sd"],"reliability":.99})
        rec=reconcile_observations(obs,z)
        em=emissions_kg(rec.estimate,s["tonnes"],s["factor"])
        lo=emissions_kg(rec.lower,s["tonnes"],s["factor"]); hi=emissions_kg(rec.upper,s["tonnes"],s["factor"])
        results.append({**s,"observations_dict":obs,"rec":rec,"distance_km":rec.estimate,"lower_km":rec.lower,"upper_km":rec.upper,"emissions_kg":em,"emissions_low":lo,"emissions_high":hi,"uncertainty_kg":(hi-lo)/2,"spread_pct":rec.spread*100,"confidence_pct":rec.confidence*100})
    return results


def chart_layout(fig,height=330):
    fig.update_layout(height=height,plot_bgcolor="white",paper_bgcolor="white",font=dict(family="DM Sans",color="#31463a"),margin=dict(l=12,r=12,t=28,b=18),hoverlabel=dict(bgcolor="white"))
    return fig

# Sidebar controls
with st.sidebar:
    st.markdown("## 🌿 EviCarb")
    st.caption("CARBON EVIDENCE INTELLIGENCE")
    st.divider()
    budget=st.slider("Verification budget (cost units)",0,250,100,5)
    z=st.select_slider("Uncertainty interval",options=[1.0,1.645,1.96,2.576],value=1.96,format_func=lambda x:{1.0:"68%",1.645:"90%",1.96:"95%",2.576:"99%"}[x])
    st.divider()
    st.markdown("**Workspace data**")
    st.caption(f"{len(st.session_state.shipments)} shipment records · SQLite persistence enabled")
    if st.button("Restore synthetic demo data",use_container_width=True):
        st.session_state.shipments=DEMO.copy(); db.clear_shipments(); st.rerun()
    st.caption("Demo organizations and values are fictional. Emission factors are illustrative.")

rows=compute(st.session_state.shipments,corrections,z)
if not rows:
    st.warning("No shipment records are loaded. Import a CSV or Excel file in Data & imports.")
    st.stop()
df=pd.DataFrame([{k:r[k] for k in ["shipment_id","supplier","manufacturer","period","tonnes","factor","reported_distance_km","distance_km","lower_km","upper_km","emissions_kg","uncertainty_kg","spread_pct","confidence_pct"]} for r in rows])
graph,graph_results,dependencies=graph_reconcile(st.session_state.shipments,corrections,z)
selected_id=st.session_state.selected_shipment if st.session_state.selected_shipment in df.shipment_id.tolist() else rows[0]["shipment_id"]
selected=next(r for r in rows if r["shipment_id"]==selected_id)
portfolio_emissions=df.emissions_kg.sum(); uncertainty=df.uncertainty_kg.sum(); avg_conf=df.confidence_pct.mean(); review_count=int((df.spread_pct>5).sum())

st.markdown("<div class='hero'><div class='eyebrow'>Climate data · Evidence intelligence · Decision support</div><h1>🌿 EviCarb</h1><p>Carbon data reconciliation, supplier dependency intelligence & adaptive evidence verification</p></div>",unsafe_allow_html=True)
# Portfolio KPI cards
metrics=[("PORTFOLIO EMISSIONS",f"{portfolio_emissions:,.0f} kg", "Estimated transport emissions · CO₂e"),("NEEDS REVIEW",str(review_count),"Shipments with source spread above 5%"),("DATA CONFIDENCE",f"{avg_conf:.0f}%","Model-derived indicator, not assurance"),("UNCERTAINTY EXPOSURE",f"±{uncertainty:,.0f} kg","Sum of shipment interval half-widths")]
cols=st.columns(4)
for c,(label,value,foot) in zip(cols,metrics): c.markdown(f"<div class='metric'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-foot'>{foot}</div></div>",unsafe_allow_html=True)
st.write("")
tabs=st.tabs(["Overview","Reconcile","Supplier graph","Evidence optimizer","Scenario lab","Data & imports","Learning & audit","Methodology"])

# OVERVIEW
with tabs[0]:
    left,right=st.columns([1.45,1])
    with left:
        st.subheader("Emissions by shipment")
        fig=px.bar(df,x="shipment_id",y="emissions_kg",color="supplier",text_auto=".0f",labels={"shipment_id":"Shipment","emissions_kg":"Estimated emissions (kg CO₂e)","supplier":"Logistics provider"},color_discrete_sequence=["#1f6749","#78a98b","#b7cdbd"])
        st.plotly_chart(chart_layout(fig,350),use_container_width=True)
    with right:
        st.subheader("Confidence by shipment")
        fig=px.bar(df,x="confidence_pct",y="shipment_id",orientation="h",color="confidence_pct",range_color=[0,100],color_continuous_scale=["#e8b36e","#a9c99f","#26734f"],labels={"confidence_pct":"Confidence indicator (%)","shipment_id":"Shipment"})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(chart_layout(fig,350),use_container_width=True)
    st.subheader("Reconciliation queue")
    q=df[["shipment_id","supplier","manufacturer","distance_km","spread_pct","emissions_kg","confidence_pct"]].rename(columns={"shipment_id":"Shipment","supplier":"Logistics provider","manufacturer":"Manufacturer","distance_km":"Reconciled km","spread_pct":"Source spread %","emissions_kg":"Estimated kg CO₂e","confidence_pct":"Confidence %"})
    st.dataframe(q,hide_index=True,use_container_width=True)
    st.info("Workflow: collect source records → link suppliers and evidence → reconcile measurements → quantify uncertainty → prioritize verification → record human-approved corrections.")

# RECONCILE
with tabs[1]:
    st.subheader("Shipment evidence reconciliation")
    chosen_id=st.selectbox("Select shipment",df.shipment_id.tolist(),index=df.shipment_id.tolist().index(selected_id),format_func=lambda x:f"{x} · {next(r['supplier'] for r in rows if r['shipment_id']==x)}")
    st.session_state.selected_shipment=chosen_id
    selected=next(r for r in rows if r["shipment_id"]==chosen_id); rec=selected["rec"]
    c1,c2=st.columns([1.2,1])
    with c1:
        st.markdown("#### Source observations and model weights")
        odf=pd.DataFrame([{"Source":o["source"],"Value km":o["value"],"Reliability prior":o["reliability"],"Weight":rec.weights.get(o["source"],0),"Residual km":rec.residuals.get(o["source"],0)} for o in selected["observations_dict"]])
        st.dataframe(odf,hide_index=True,use_container_width=True)
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=[rec.lower,rec.upper],y=[1,1],mode="lines",line=dict(color="#85b89a",width=13),name="Uncertainty interval"))
        fig.add_trace(go.Scatter(x=[rec.estimate],y=[1],mode="markers+text",text=[f"Consensus {rec.estimate:.1f} km"],textposition="top center",marker=dict(size=15,color="#18563c"),name="Consensus"))
        for o in selected["observations_dict"]: fig.add_trace(go.Scatter(x=[o["value"]],y=[1.12],mode="markers",name=o["source"],marker=dict(size=10)))
        fig.update_layout(yaxis_visible=False,xaxis_title="Reported distance (km)",legend=dict(orientation="h",y=-.3))
        st.plotly_chart(chart_layout(fig,260),use_container_width=True)
    with c2:
        st.markdown("#### Reconciled result")
        st.metric("Robust consensus",f"{rec.estimate:,.1f} km")
        st.metric("Uncertainty interval",f"{rec.lower:,.1f} – {rec.upper:,.1f} km")
        st.metric("Estimated emissions",f"{selected['emissions_kg']:,.1f} kg CO₂e")
        st.metric("Source disagreement",f"{rec.spread*100:.1f}%")
        st.caption("Consensus is a decision-support estimate, not proof that a source is correct.")
    st.markdown("#### Add independently verified evidence")
    with st.form("verified_evidence"):
        a,b,c=st.columns(3)
        source=a.selectbox("Evidence type",["Verified GPS record","Audited fuel ledger","Signed carrier record","Field-verified measurement"])
        value=b.number_input("Verified distance (km)",min_value=1.0,max_value=10000.0,value=float(round(rec.estimate,1)))
        sd=c.number_input("Measurement standard deviation (km)",min_value=.1,max_value=500.0,value=3.0)
        note=st.text_input("Reviewer note")
        if st.form_submit_button("Save evidence and recalculate",type="primary"):
            db.add_correction(chosen_id,source,value,sd,note); st.success("Saved to local SQLite database. All dependent calculations will refresh."); st.rerun()

# GRAPH
with tabs[2]:
    st.subheader("Multi-tier supplier & evidence dependency graph")
    st.caption("This graph is generated from the loaded shipment records and evidence. Select a shipment or supplier to inspect its connected provenance chain. Nodes and edges are data-backed, not hard-coded illustrations.")
    supplier_options=["All suppliers"]+sorted(df.supplier.unique().tolist())
    supplier_filter=st.selectbox("Focus graph",supplier_options)
    focus_ships=st.session_state.shipments if supplier_filter=="All suppliers" else [s for s in st.session_state.shipments if s["supplier"]==supplier_filter]
    focus_corrections=corrections
    g,gres,gdeps=graph_reconcile(focus_ships,focus_corrections,z)
    node_map={n["id"]:n for n in g["nodes"]}
    # Layered layout: organization → provider tier → shipment → evidence → calculation.
    layer={"Manufacturer":0,"Logistics provider":1,"Subcontractor":2,"Shipment":3,"Evidence":4,"Calculation":5}
    by_layer={k:[] for k in layer}
    for n in g["nodes"]: by_layer[n["kind"]].append(n)
    positions={}
    for kind,nodes in by_layer.items():
        for i,n in enumerate(nodes): positions[n["id"]]=(layer[kind],-i-(len(nodes)-1)*.15)
    edge_x=[];edge_y=[]
    for e in g["edges"]:
        if e["source"] in positions and e["target"] in positions:
            x0,y0=positions[e["source"]];x1,y1=positions[e["target"]]
            edge_x += [x0,x1,None];edge_y += [y0,y1,None]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=edge_x,y=edge_y,mode="lines",line=dict(width=1.5,color="#b6c8bc"),hoverinfo="skip",showlegend=False))
    palette={"Manufacturer":"#dcebe2","Logistics provider":"#c8e2d1","Subcontractor":"#e1eee5","Shipment":"#d9e8f6","Evidence":"#fff0d8","Calculation":"#c5e5d0"}
    for kind,nodes in by_layer.items():
        if not nodes: continue
        xs=[positions[n["id"]][0] for n in nodes];ys=[positions[n["id"]][1] for n in nodes]
        hover=[f"{n['label']}<br>Type: {kind}<br>{json.dumps(n['meta'])}" for n in nodes]
        fig.add_trace(go.Scatter(x=xs,y=ys,mode="markers+text",text=[n["label"] for n in nodes],textposition="middle right",hovertext=hover,hoverinfo="text",marker=dict(size=22,color=palette[kind],line=dict(color="#668575",width=1.2)),name=kind))
    fig.update_layout(height=max(470,100+len(g["nodes"])*13),xaxis=dict(tickvals=list(layer.values()),ticktext=list(layer.keys()),range=[-.4,5.9],showgrid=False,zeroline=False),yaxis=dict(visible=False,showgrid=False),legend=dict(orientation="h",y=-.12),dragmode="pan")
    st.plotly_chart(chart_layout(fig,max(470,100+len(g["nodes"])*13)),use_container_width=True,config={"scrollZoom":True})
    edge_df=pd.DataFrame(g["edges"])
    with st.expander("Inspect graph relationships"):
        st.dataframe(edge_df.rename(columns={"source":"From node","target":"To node","relation":"Relationship"}),hide_index=True,use_container_width=True)
    st.markdown("#### Graph-connected reconciliation results")
    st.dataframe(pd.DataFrame(gres).rename(columns={"shipment_id":"Shipment","estimate_km":"Graph-linked estimate (km)","lower_km":"Lower bound","upper_km":"Upper bound","spread_pct":"Source spread %","emissions_kg":"Emissions kg CO₂e","confidence_pct":"Confidence %","source_count":"Evidence sources"})[["Shipment","Graph-linked estimate (km)","Lower bound","Upper bound","Source spread %","Emissions kg CO₂e","Confidence %","Evidence sources"]],hide_index=True,use_container_width=True)
    st.markdown("#### Global constrained supplier-network reconciliation")
    st.write("Solves all shipment distances jointly. Optional supplier-level aggregate constraints couple multiple shipments into one optimization problem.")
    with st.expander("Add supplier aggregate constraints",expanded=False):
        constraint_supplier=st.selectbox("Supplier for aggregate constraint",sorted({x["supplier"] for x in focus_ships}))
        supplier_ids=[x["shipment_id"] for x in focus_ships if x["supplier"]==constraint_supplier]
        selected_constraint_ids=st.multiselect("Shipments included in supplier aggregate",supplier_ids,default=supplier_ids)
        aggregate_total=st.number_input("Supplier aggregate distance (km)",min_value=0.0,value=float(sum(next(x for x in focus_ships if x["shipment_id"]==sid)["reported_distance_km"] for sid in selected_constraint_ids)) if selected_constraint_ids else 0.0,step=10.0)
        aggregate_sd=st.number_input("Aggregate measurement SD (km)",min_value=.1,value=15.0,step=1.0)
        add_constraint=st.button("Run global constrained reconciliation",type="primary")
    constraints=st.session_state.get("network_constraints",[])
    if add_constraint and selected_constraint_ids:
        constraints=[c for c in constraints if not (c["supplier"]==constraint_supplier and set(c["shipment_ids"])==set(selected_constraint_ids))]
        constraints.append({"supplier":constraint_supplier,"shipment_ids":selected_constraint_ids,"total_km":aggregate_total,"sd_km":aggregate_sd})
        st.session_state.network_constraints=constraints
    try:
        global_result=global_network_reconcile(focus_ships,focus_corrections,constraints,z)
        if global_result.get("results"):
            st.metric("Global weighted objective",f"{global_result['objective']:.4f}")
            st.caption(f"Solver: {global_result['solver']} · Aggregate constraints used: {global_result['constraints_used']} · Success: {global_result.get('success',False)}")
            st.dataframe(pd.DataFrame(global_result["results"]),hide_index=True,use_container_width=True)
        else: st.info(global_result.get("warning","No network observations available."))
    except Exception as exc:
        st.error(f"Global optimization unavailable: {exc}. Install scipy with: python -m pip install scipy")
    st.markdown("#### Shared-entity dependency propagation")
    dep_rows=[{"Shipment":k,"Other shipments connected through shared supplier/manufacturer":", ".join(v) if v else "No other linked shipment"} for k,v in gdeps.items()]
    st.dataframe(pd.DataFrame(dep_rows),hide_index=True,use_container_width=True)
    st.markdown("#### Graph-based portfolio counterfactuals")
    gc=graph_counterfactuals(focus_ships,focus_corrections)
    cdf=pd.DataFrame(gc["scenarios"])
    if not cdf.empty:
        cf=px.bar(cdf,x="removed_source",y="change_pct",color="change_pct",color_continuous_scale=["#d17b63","#e8d6a1","#4d9670"],labels={"removed_source":"Evidence source removed","change_pct":"Portfolio emissions change (%)"})
        st.plotly_chart(chart_layout(cf,300),use_container_width=True)
        st.caption("Each scenario removes one source type across the selected graph scope, then reruns reconciliation for all affected shipments. This is sensitivity analysis, not source-truth adjudication.")
    st.markdown("#### Graph-aware shared verification planning")
    graph_plan=optimize_graph_verification(focus_ships,focus_corrections,budget)
    gp1,gp2=st.columns(2)
    gp1.metric("Selected shared audits",len(graph_plan["selected"]))
    gp2.metric("Estimated portfolio benefit",f"{graph_plan['estimated_benefit_kg']:.2f} kg CO₂e")
    if graph_plan["selected"]:
        st.dataframe(pd.DataFrame(graph_plan["selected"])[["action","entity","coverage_count","affected_shipments","cost","estimated_benefit_kg","value_per_cost"]],hide_index=True,use_container_width=True)
    else:
        st.info("Increase the verification budget to select a shared supplier audit.")
    st.caption("This graph-aware knapsack treats shared supplier/subcontractor audits as actions covering connected shipments. Benefit estimates are heuristic and overlapping scopes may overstate additive benefit; validate against measured audit outcomes.")

# OPTIMIZER
with tabs[3]:
    st.subheader("Adaptive evidence & verification budget")
    actions=evidence_actions(selected["rec"],selected["observations_dict"],selected["tonnes"],selected["factor"])
    chosen,benefit=optimize_verification_budget(actions,budget)
    ac=pd.DataFrame(actions)
    st.dataframe(ac.rename(columns={"action":"Evidence to request","cost":"Cost units","uncertainty_reduction_km":"Expected km reduction","estimated_emissions_uncertainty_reduction_kg":"Expected kg CO₂e reduction","value_per_cost":"Benefit / cost","reason":"Why it helps"}),hide_index=True,use_container_width=True)
    a,b,c=st.columns(3);a.metric("Selected cost",f"{sum(x['cost'] for x in chosen):.0f} / {budget}");b.metric("Expected uncertainty reduction",f"{benefit:.2f} kg CO₂e");c.metric("Actions selected",len(chosen))
    if chosen: st.success("Selected plan: "+" · ".join(x["action"] for x in chosen))
    st.caption("Exact 0/1 knapsack over the available illustrative evidence actions. Benefit assumptions must be calibrated against observed verification outcomes.")
    fig=px.bar(ac,x="action",y="value_per_cost",color="value_per_cost",color_continuous_scale=["#d9e9df","#236b4b"],labels={"action":"Evidence action","value_per_cost":"Estimated benefit per cost unit"});fig.update_layout(xaxis_tickangle=-18,coloraxis_showscale=False)
    st.plotly_chart(chart_layout(fig,330),use_container_width=True)

# SCENARIOS
with tabs[4]:
    st.subheader("Counterfactual & what-if scenario lab")
    sc=pd.DataFrame(counterfactuals(selected["observations_dict"],selected["tonnes"],selected["factor"]))
    cf=px.bar(sc,x="scenario",y="emissions_kg",color="emissions_kg",color_continuous_scale=["#cce1d2","#216746"],labels={"scenario":"Evidence scenario","emissions_kg":"Estimated emissions (kg CO₂e)"});cf.update_layout(xaxis_tickangle=-20,coloraxis_showscale=False)
    st.plotly_chart(chart_layout(cf,350),use_container_width=True)
    st.dataframe(sc.rename(columns={"scenario":"Scenario","distance_km":"Distance km","emissions_kg":"Emissions kg CO₂e","change_pct":"Change %"}),hide_index=True,use_container_width=True)
    st.markdown("#### Change the assumptions")
    a,b,c=st.columns(3);dist=a.number_input("Alternative distance (km)",min_value=1.0,value=float(selected["distance_km"]),step=5.0);mass=b.number_input("Shipment mass (tonnes)",min_value=.1,value=float(selected["tonnes"]),step=.5);factor=c.number_input("Emission factor (kg CO₂e / tonne-km)",min_value=.001,value=float(selected["factor"]),step=.001,format="%.3f")
    alt=emissions_kg(dist,mass,factor);st.metric("Scenario emissions",f"{alt:,.2f} kg CO₂e",f"{(alt-selected['emissions_kg'])/max(selected['emissions_kg'],1e-9)*100:+.2f}% vs reconciled estimate")

# DATA IMPORTS
with tabs[5]:
    st.subheader("Import operational evidence data")
    st.write("Upload structured CSV or Excel shipment records. For PDFs, EviCarb extracts text for review; it does not silently convert unverified text into trusted measurements.")
    uploaded=st.file_uploader("Upload CSV, XLSX or text-based PDF",type=["csv","xlsx","pdf"])
    if uploaded:
        try:
            if uploaded.name.lower().endswith(".csv"):
                frame=pd.read_csv(uploaded)
                st.dataframe(frame.head(20),use_container_width=True)
                if st.button("Validate and import CSV",type="primary"):
                    parsed=normalize_upload(frame);st.session_state.shipments=parsed;db.save_shipments(parsed);db.log_import(uploaded.name,len(parsed));db.log_event("Dataset replaced",uploaded.name,f"Loaded {len(parsed)} shipment records");st.success(f"Imported {len(parsed)} shipments.");st.rerun()
            elif uploaded.name.lower().endswith(".xlsx"):
                frame=pd.read_excel(uploaded)
                st.dataframe(frame.head(20),use_container_width=True)
                if st.button("Validate and import Excel",type="primary"):
                    parsed=normalize_upload(frame);st.session_state.shipments=parsed;db.save_shipments(parsed);db.log_import(uploaded.name,len(parsed));db.log_event("Dataset replaced",uploaded.name,f"Loaded {len(parsed)} shipment records");st.success(f"Imported {len(parsed)} shipments.");st.rerun()
            else:
                try:
                    from pypdf import PdfReader
                    reader=PdfReader(uploaded)
                    page_texts=[page.extract_text() or "" for page in reader.pages]
                    text="\n".join(page_texts)
                    st.text_area("Extracted PDF text",text,height=220)
                    semantic=extract_semantic_pdf_fields(page_texts)
                    st.markdown("#### Semantic field extraction candidates")
                    if semantic["fields"]:
                        st.dataframe(pd.DataFrame(semantic["provenance"]),hide_index=True,use_container_width=True)
                        st.json(semantic["fields"])
                    if semantic["missing_required"]:
                        st.warning("Missing required fields: "+", ".join(semantic["missing_required"]))
                    else:
                        st.success("Required fields were detected. Review every candidate and approve before import.")
                        if st.button("Approve extracted PDF record and import",type="primary"):
                            f=semantic["fields"]
                            parsed=[{"shipment_id":str(f["shipment_id"]),"supplier":str(f["supplier"]),"manufacturer":str(f["manufacturer"]),"period":"PDF-import","reported_distance_km":float(f["reported_distance_km"]),"tonnes":float(f["tonnes"]),"factor":float(f.get("factor",.1)),"tiers":[],"observations":[("Supplier spreadsheet",float(f["reported_distance_km"]),max(float(f["reported_distance_km"])*.05,1))]}]
                            st.session_state.shipments=parsed;db.save_shipments(parsed);db.log_import(uploaded.name,1);db.log_event("Semantic PDF import",uploaded.name,json.dumps(semantic["provenance"]));st.success("Approved candidate imported.");st.rerun()
                    st.caption(semantic["warning"])
                except Exception as exc: st.error(f"Could not extract PDF text: {exc}")
        except Exception as exc: st.error(f"Import validation failed: {exc}")
    st.markdown("#### Required structured columns")
    st.code("shipment_id, supplier, manufacturer, reported_distance_km, tonnes\nOptional: period, factor, subcontractors\nOptional evidence: gps_telematics_km, gps_telematics_sd_km, fuel_invoice_km, fuel_invoice_sd_km")
    st.download_button("Download CSV template",data=pd.DataFrame([{"shipment_id":"SHIP-001","supplier":"Carrier A","manufacturer":"Manufacturer A","period":"2026-Q4","reported_distance_km":500,"tonnes":10,"factor":.1,"subcontractors":"Subcontractor B > Fleet C","gps_telematics_km":490,"gps_telematics_sd_km":5,"fuel_invoice_km":510,"fuel_invoice_sd_km":12}]).to_csv(index=False),file_name="evicarb_import_template.csv",mime="text/csv")
    imports=db.get_imports()
    if imports: st.markdown("#### Import history");st.dataframe(pd.DataFrame(imports),hide_index=True,use_container_width=True)

# LEARNING AND AUDIT
with tabs[6]:
    st.subheader("Correction feedback, pattern learning & audit trail")
    flags=detect_patterns([{**r,"reconciled_distance_km":r["distance_km"]} for r in rows])
    feedback=db.get_feedback()
    st.markdown("#### Explainable reporting pattern flags")
    if flags: st.dataframe(pd.DataFrame(flags),hide_index=True,use_container_width=True)
    else: st.success("No configured review patterns were triggered.")
    st.caption("Flags are review signals, not fraud determinations.")
    if flags:
        with st.form("feedback_form"):
            f1,f2=st.columns(2);supplier=f1.selectbox("Supplier",sorted({x["supplier"] for x in flags}));pattern=f2.selectbox("Pattern",sorted({x["pattern"] for x in flags}));confirmed=st.radio("Reviewer assessment",["Confirmed issue","Not an issue"],horizontal=True);note=st.text_input("Feedback note")
            if st.form_submit_button("Save reviewer feedback"):
                db.add_feedback(supplier,pattern,confirmed=="Confirmed issue",note);db.log_event("Pattern feedback",supplier,f"{pattern}: {confirmed}. {note}");st.success("Feedback stored in SQLite.");st.rerun()
    if feedback:
        st.markdown("#### Historical reviewer feedback")
        fdf=pd.DataFrame(feedback);fdf["confirmed"] = fdf["confirmed"].map({1:"Confirmed",0:"Not confirmed"});st.dataframe(fdf,hide_index=True,use_container_width=True)
        st.markdown("#### Feedback-adaptive pattern scores")
        learned=pd.DataFrame(feedback_pattern_scores(db.get_feedback()))
        if not learned.empty:
            st.dataframe(learned.rename(columns={"supplier":"Supplier","pattern":"Pattern","confirmed_reviews":"Confirmed reviews","dismissed_reviews":"Dismissed reviews","posterior_review_probability":"Smoothed review probability"}),hide_index=True,use_container_width=True)
        st.caption("Bayesian scores remain available as a transparent baseline. The supervised model below is trained only when sufficient human-labelled examples exist.")
        training_records=[{**r,"reconciled_distance_km":r["distance_km"],"evidence_count":len(r["observations_dict"])} for r in rows]
        ml_result=train_feedback_error_model(training_records,db.get_feedback())
        if ml_result.get("trained"):
            st.success(f"Feedback classifier trained on {ml_result['samples']} matched examples ({ml_result['positive']} confirmed, {ml_result['negative']} dismissed).")
            if ml_result.get("cv_f1_mean") is not None: st.metric("Stratified cross-validation F1 (small-sample estimate)",f"{ml_result['cv_f1_mean']:.3f}")
            st.warning(ml_result["warning"])
        else:
            st.info("Supervised model not trained yet: "+ml_result["reason"])
            st.caption("Collect at least 8 matched feedback examples across both classes. The model is a review-prioritization aid, not a fraud detector.")
    st.markdown("#### Persistent correction history")
    corrdf=pd.DataFrame(corrections)
    if not corrdf.empty: st.dataframe(corrdf,hide_index=True,use_container_width=True)
    else: st.caption("No reviewer corrections saved yet.")
    audit=db.get_audit()
    if audit: st.markdown("#### Audit log");st.dataframe(pd.DataFrame(audit),hide_index=True,use_container_width=True)
    st.download_button("Export current reconciliation CSV",data=df.to_csv(index=False).encode(),file_name="evicarb_reconciliation.csv",mime="text/csv")

# METHODOLOGY
with tabs[7]:
    st.subheader("How EviCarb works")
    st.markdown(r"""
**1. Reliability-weighted robust reconciliation**

Each source has an observation `xᵢ`, a source reliability prior `rᵢ` and measurement standard deviation `σᵢ`. Initial weights are proportional to `rᵢ / σᵢ²`. Huber-style iterative reweighting reduces the influence of large residuals.

\[\hat{x}=\frac{\sum_i w_i x_i}{\sum_i w_i},\quad w_i\propto\frac{r_i}{\sigma_i^2}h_i\]

**2. Uncertainty interval**

The prototype combines weighted measurement variance and observed disagreement, then applies a selected normal multiplier.

\[CI=\hat{x}\pm z\sqrt{\sigma^2_{measurement}+\sigma^2_{disagreement}}\]

This interval is a prototype estimate and is not calibrated as a formal statistical coverage guarantee.

**3. Transport emissions**

\[E_{kgCO_2e}=distance_{km}\times mass_{tonnes}\times EF_{kgCO_2e/(tonne\cdot km)}\]

**4. Graph-linked reconciliation**

The graph is built from manufacturer, logistics provider, optional subcontractor tiers, shipment, evidence and calculation entities. Shared manufacturer/provider nodes connect related shipments. Reconciliation runs for each shipment using the evidence attached to its shipment node; graph traversal identifies related shipments and graph-wide counterfactuals remove a source type across the selected network before recalculating all affected shipments.

**5. Evidence optimization**

The current evidence actions have illustrative costs and heuristic benefits. An exact 0/1 knapsack selects the combination with the highest estimated benefit under the budget.

\[\max\sum_j b_j y_j\quad s.t.\quad\sum_j c_jy_j\le B,\quad y_j\in\{0,1\}\]

**6. Persistence and feedback**

SQLite stores reviewer corrections, import events, feedback and audit events across application restarts. Feedback is stored for future model development; this version does not train a self-learning ML model.

**7. Document ingestion**

CSV and XLSX files can be validated and imported into the shipment schema. PDF text can be extracted for human review. PDF extraction is not yet automated semantic field mapping or evidence authentication.

---
**Decision-support safeguards:** Synthetic demo values, source priors and emission factors are illustrative. Pattern flags are not fraud findings. A high confidence indicator is not proof of truth, compliance or assurance. Human review is required for material corrections and reporting decisions.
""")

st.markdown("<div style='text-align:center;color:#87958c;font-size:.75rem;padding:26px 0 4px'>EVICARB · RESEARCH PROTOTYPE · DECISION SUPPORT, NOT CARBON CERTIFICATION</div>",unsafe_allow_html=True)
