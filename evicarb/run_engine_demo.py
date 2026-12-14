"""Run EviCarb's graph and reconciliation engine from PowerShell."""
from engine import graph_reconcile, graph_counterfactuals, optimize_graph_verification

shipments = [
    {
        "shipment_id": "SHIP-001",
        "supplier": "Carrier A",
        "manufacturer": "Manufacturer A",
        "period": "2026-Q4",
        "reported_distance_km": 500,
        "tonnes": 10,
        "factor": 0.1,
        "tiers": ["Regional Carrier", "Fleet Partner"],
        "observations": [
            ("GPS telematics", 490, 5),
            ("Fuel invoice", 510, 12),
            ("Manufacturer claim", 500, 20),
        ],
    },
    {
        "shipment_id": "SHIP-002",
        "supplier": "Carrier A",
        "manufacturer": "Manufacturer A",
        "period": "2026-Q4",
        "reported_distance_km": 520,
        "tonnes": 8,
        "factor": 0.1,
        "tiers": ["Regional Carrier"],
        "observations": [
            ("GPS telematics", 515, 5),
            ("Fuel invoice", 525, 12),
        ],
    },
]

graph, results, dependencies = graph_reconcile(shipments)
print("\n=== EVICARB GRAPH ENGINE ===")
print(f"Nodes: {len(graph['nodes'])} | Edges: {len(graph['edges'])}")
for result in results:
    print(f"{result['shipment_id']}: {result['estimate_km']:.2f} km "
          f"[{result['lower_km']:.2f}, {result['upper_km']:.2f}] km; "
          f"{result['emissions_kg']:.2f} kg CO2e")
print("Shared-entity dependencies:", dependencies)

print("\n=== GRAPH COUNTERFACTUALS ===")
for scenario in graph_counterfactuals(shipments)["scenarios"]:
    print(scenario)

print("\n=== GRAPH-AWARE VERIFICATION PLAN ===")
plan = optimize_graph_verification(shipments, budget=100)
for action in plan["selected"]:
    print(action["action"], action["entity"], action["affected_shipments"],
          "cost=", action["cost"], "estimated benefit=", round(action["estimated_benefit_kg"], 3))
print("Estimated benefit:", round(plan["estimated_benefit_kg"], 3), "kg CO2e")
