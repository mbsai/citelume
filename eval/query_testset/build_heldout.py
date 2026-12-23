"""
Held-out questions for the fallback question parser: written before the typed extractor (services/concept_ner.py)
was tuned on queries.jsonl, and scored only once tuning is done. Same format as build_testset.py.
Writes eval/query_testset/heldout.jsonl.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "heldout.jsonl"
R = []


def q(query, required, forbidden=()):
    R.append({"id": f"H{len(R) + 1:03d}", "source": "heldout", "query": query,
              "required": [list(c) for c in required], "forbidden": list(forbidden)})


q("How long do honey bees take to learn a floral scent after exposure to imidacloprid",
  [("honey bee", "bees", "apis mellifera"), ("imidacloprid", "neonicotinoid")], ("long", "take", "exposure"))
q("Effect of omega-3 fatty acids on triglyceride levels in hypertriglyceridaemia",
  [("omega-3 fatty acids", "omega-3", "fish oil"), ("triglyceride", "hypertriglyceridaemia", "hypertriglyceridemia")], ("effect", "levels"))
q("What is the incubation period of Plasmodium falciparum in Anopheles mosquitoes",
  [("plasmodium falciparum", "plasmodium"), ("anopheles", "mosquito", "mosquitoes")], ("period",))
q("Gene expression changes in Arabidopsis roots exposed to salt stress",
  [("arabidopsis",), ("salt stress", "salinity", "salt")], ("changes", "exposed"))
q("How many generations does it take for E. coli to evolve antibiotic resistance in the lab",
  [("escherichia coli", "e. coli"), ("antibiotic resistance", "resistance")], ("generations", "many", "take", "lab"))
q("Lead exposure and cognitive development in young children",
  [("lead", "lead exposure", "lead poisoning"), ("cognitive development", "cognition", "neurodevelopment")], ("young", "children", "exposure"))
q("dose response of caffeine on reaction time in sleep deprived adults",
  [("caffeine",), ("sleep deprivation", "sleep deprived", "reaction time")], ("dose", "response", "adults"))
q("Saccharomyces cerevisiae fermentation of xylose for bioethanol production",
  [("saccharomyces cerevisiae", "yeast"), ("xylose",)], ("production",))
q("Does tai chi improve balance and prevent falls in older people?",
  [("tai chi",), ("falls", "balance", "accidental falls")], ("improve", "prevent", "older", "people"))
q("Prevalence of hepatitis B among pregnant women in sub-Saharan Africa",
  [("hepatitis b",), ("pregnant women", "pregnancy")], ("prevalence", "africa"))
q("Iron supplementation and malaria risk in African children",
  [("iron", "iron supplementation"), ("malaria",)], ("risk", "children", "african"))
q("Neural stem cell transplantation for spinal cord injury in rats",
  [("neural stem cell", "stem cell transplantation", "stem cells"), ("spinal cord injury",)], ("rats",))
q("cadmium toxicity in earthworms Eisenia fetida",
  [("cadmium",), ("earthworm", "earthworms", "eisenia fetida", "eisenia")], ("toxicity",))
q("Role of the gut-brain axis in autism spectrum disorder",
  [("gut-brain axis", "gut microbiota", "microbiome"), ("autism spectrum disorder", "autism")], ("role",))
q("Transcranial magnetic stimulation for treatment of major depressive disorder",
  [("transcranial magnetic stimulation", "tms"), ("major depressive disorder", "depression")], ("treatment",))
q("What temperature is needed to kill Salmonella in chicken meat",
  [("salmonella",), ("chicken", "poultry", "meat")], ("temperature", "needed", "kill"))
q("biofilm formation by Staphylococcus aureus on titanium implants",
  [("staphylococcus aureus", "s. aureus"), ("biofilm", "titanium implants", "implants")], ("formation",))
q("Seasonal variation in vitamin D levels in Scandinavian populations",
  [("vitamin d",), ("seasonal variation", "season", "seasons")], ("levels", "populations", "scandinavian"))
q("Photosynthetic efficiency of C4 versus C3 crops under elevated CO2",
  [("photosynthesis", "photosynthetic efficiency"), ("elevated co2", "carbon dioxide", "co2")], ("crops",))
q("mRNA vaccine efficacy against SARS-CoV-2 variants in elderly people",
  [("mrna vaccine", "mrna vaccines", "covid-19 vaccines"), ("sars-cov-2", "covid-19")], ("efficacy", "variants", "elderly", "people"))
q("Deep brain stimulation outcomes in Parkinson's disease after 5 years",
  [("deep brain stimulation",), ("parkinson", "parkinson's disease")], ("outcomes", "years"))
q("Chlorhexidine mouthwash for prevention of ventilator-associated pneumonia",
  [("chlorhexidine",), ("ventilator-associated pneumonia", "pneumonia")], ("prevention", "mouthwash"))
q("Does birth by caesarean section change the infant gut microbiota?",
  [("caesarean section", "cesarean section"), ("gut microbiota", "microbiome")], ("change", "infant", "birth"))
q("Thermal tolerance of coral reef fish under ocean warming",
  [("coral reef fish", "coral reef", "fish"), ("ocean warming", "thermal tolerance", "temperature")], ("tolerance",))
q("Melatonin and jet lag in airline crew",
  [("melatonin",), ("jet lag",)], ("airline", "crew"))
q("How quickly does insulin resistance develop on a high fructose diet in rats",
  [("insulin resistance",), ("fructose", "high fructose diet")], ("quickly", "develop", "rats"))
q("rapamycin and lifespan extension in mice",
  [("rapamycin", "sirolimus"), ("lifespan", "longevity")], ("extension", "mice"))
q("Electronic cigarettes for smoking cessation",
  [("electronic cigarettes", "e-cigarettes"), ("smoking cessation",)])
q("Arsenic in groundwater and skin lesions in Bangladesh",
  [("arsenic",), ("skin lesions", "arsenicosis", "groundwater")], ("bangladesh",))
q("Methods to measure soil organic carbon stocks",
  [("soil organic carbon", "soil carbon")], ("methods", "measure", "stocks"))
q("Telomere length and psychological stress in caregivers",
  [("telomere", "telomere length"), ("psychological stress", "stress")], ("length", "caregivers"))
q("RNA interference against white spot syndrome virus in shrimp",
  [("rna interference", "rnai"), ("white spot syndrome virus", "wssv", "shrimp")])
q("what happens to the liver after long term paracetamol use",
  [("liver", "hepatotoxicity", "liver injury"), ("paracetamol", "acetaminophen")], ("happens", "long", "term", "use"))
q("how much exercise is needed to lower blood pressure",
  [("exercise", "physical activity"), ("blood pressure", "hypertension")], ("much", "needed", "lower"))
q("Comparison of PCR and culture for detecting Mycobacterium tuberculosis",
  [("pcr", "polymerase chain reaction", "nucleic acid amplification"), ("mycobacterium tuberculosis", "tuberculosis")], ("comparison", "culture", "detecting"))
q("ketogenic diet in children with drug-resistant epilepsy",
  [("ketogenic diet",), ("drug-resistant epilepsy", "epilepsy")], ("children",))
q("Nanoparticle toxicity in Daphnia magna",
  [("nanoparticle", "nanoparticles", "silver nanoparticles"), ("daphnia magna", "daphnia")], ("toxicity",))
q("Sex differences in pain sensitivity",
  [("sex differences", "sex"), ("pain sensitivity", "pain")], ("differences",))
q("Wnt signalling in colorectal cancer stem cells",
  [("wnt", "wnt signalling", "wnt signaling"), ("colorectal cancer",)], ("cells",))
q("time to recovery of smell after COVID-19 infection",
  [("smell", "olfactory dysfunction", "anosmia"), ("covid-19", "sars-cov-2")], ("time", "recovery", "infection"))


def main() -> int:
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R))
    print(f"{len(R)} held-out questions -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
