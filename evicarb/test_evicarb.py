import unittest
import database
from engine import (reconcile_observations, graph_reconcile, graph_counterfactuals,
                    optimize_graph_verification, emissions_kg, global_network_reconcile,
                    extract_semantic_pdf_fields, train_feedback_error_model)

class EviCarbTests(unittest.TestCase):
    def setUp(self):
        self.shipments=[
            {"shipment_id":"T-1","supplier":"Carrier X","manufacturer":"Maker A","period":"Q4","reported_distance_km":500,"tonnes":10,"factor":.1,"tiers":["Subcontractor Y"],"observations":[("GPS telematics",490,5),("Fuel invoice",510,12),("Manufacturer claim",500,20)]},
            {"shipment_id":"T-2","supplier":"Carrier X","manufacturer":"Maker A","period":"Q4","reported_distance_km":520,"tonnes":8,"factor":.1,"tiers":["Subcontractor Y"],"observations":[("GPS telematics",515,5),("Fuel invoice",525,12)]},
        ]
    def test_reconcile(self):
        r=reconcile_observations([{"source":"GPS telematics","value":490,"measurement_sd":5},{"source":"Fuel invoice","value":510,"measurement_sd":12}])
        self.assertGreater(r.estimate,490); self.assertLess(r.estimate,510); self.assertLessEqual(r.lower,r.estimate); self.assertGreaterEqual(r.upper,r.estimate)
    def test_graph_connects_shared_entities(self):
        g,res,deps=graph_reconcile(self.shipments)
        self.assertTrue(any(n["kind"]=="Subcontractor" for n in g["nodes"]))
        self.assertIn("T-2",deps["T-1"])
        self.assertEqual(len(res),2)
    def test_graph_counterfactuals(self):
        cf=graph_counterfactuals(self.shipments)
        self.assertGreater(len(cf["scenarios"]),0)
        self.assertGreater(cf["baseline_kg"],0)
    def test_graph_budget_optimizer(self):
        plan=optimize_graph_verification(self.shipments,budget=100)
        self.assertLessEqual(sum(x["cost"] for x in plan["selected"]),100)
        self.assertGreaterEqual(plan["estimated_benefit_kg"],0)
    def test_emissions(self):
        self.assertAlmostEqual(emissions_kg(100,2,.1),20)
    def test_global_network_reconciliation_uses_supplier_constraint(self):
        result=global_network_reconcile(self.shipments,supplier_constraints=[{"supplier":"Carrier X","shipment_ids":["T-1","T-2"],"total_km":1020,"sd_km":10}])
        self.assertTrue(result["success"])
        self.assertEqual(result["constraints_used"],1)
        self.assertEqual(len(result["results"]),2)
    def test_semantic_pdf_extraction(self):
        result=extract_semantic_pdf_fields(["Shipment ID: SHIP-123\nSupplier: Carrier One\nManufacturer: Maker Co\nDistance: 450 km\nShipment weight: 12 tonnes"])
        self.assertTrue(result["ready_for_review"])
        self.assertEqual(result["fields"]["reported_distance_km"],450)
        self.assertEqual(result["fields"]["tonnes"],12)
    def test_feedback_model_requires_both_classes(self):
        result=train_feedback_error_model([], [{"supplier":"X","pattern":"P","confirmed":1}] * 10)
        self.assertFalse(result["trained"])

if __name__=="__main__": unittest.main()
