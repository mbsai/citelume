"""
Query test set for the fallback question parser (no model): each question with the concepts a search must require
and general words it must never require. Writes eval/query_testset/queries.jsonl.

  real       questions users typed on the demo that the rule parser got wrong (or near copies of them)
  dev        the 11 development review titles (eval/PROTOCOL.md: the 22 test reviews are never used for development)
  synthetic  varied questions across fields and phrasings, written to probe the parser

`required` lists concepts; each concept is a list of acceptable spellings. A parse passes a concept when one of its
required search blocks contains a spelling (or a spelling contains the block's term), case and hyphens ignored.
`forbidden` words must not be a required block on their own. Expected concepts were drafted by Claude and are to be
checked by the author before the set is used for any reported result.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "queries.jsonl"

R = []


def q(source, query, required, forbidden=()):
    R.append({"id": f"Q{len(R) + 1:03d}", "source": source, "query": query,
              "required": [list(c) for c in required], "forbidden": list(forbidden)})


# ---------------------------------------------------------------- real demo questions, then nearby probes
q("real", "How much time does wild type (cantons strain) drosophila take to absorb high sucrose (sugar) diet for first generation to end i",
  [("drosophila", "fruit fly"), ("sucrose", "sugar", "high-sugar diet", "high sucrose diet")], ("time", "wild", "type", "generation"))
q("real", "Assesment of the atrazine biotransformation by aspergillus hortai",
  [("atrazine",), ("aspergillus",)], ("assessment", "assesment"))
q("real", "Does sleep quality after myocardial infarction predict recurrent cardiovascular events in India?",
  [("sleep quality", "sleep"), ("myocardial infarction",)], ("predict", "india"))
q("real", "Is poor sleep quality associated with recurrent cardiovascular events after myocardial infarction in India?",
  [("sleep quality", "sleep"), ("myocardial infarction", "cardiovascular events")], ("india", "poor"))
q("synthetic", "Spatial transcriptomics of the tumour microenvironment in triple-negative breast cancer",
  [("spatial transcriptomics",), ("triple-negative breast cancer", "breast cancer")])
q("synthetic", "What are the steps for western blot protein extraction from plant leaves",
  [("western blot", "protein extraction"), ("plant", "leaves", "leaf")], ("steps",))
q("synthetic", "how long does it take for zebrafish embryos to hatch at 28 degrees",
  [("zebrafish",), ("hatch", "hatching", "embryo")], ("long", "take", "degrees"))
q("synthetic", "protocol for isolating mitochondria from mouse liver",
  [("mitochondria", "mitochondrial isolation"), ("liver",)], ("protocol",))

# ---------------------------------------------------------------- development review titles
q("dev", "Fluoride toothpastes of different concentrations for preventing dental caries",
  [("fluoride toothpaste", "fluoride"), ("dental caries", "caries")], ("concentrations",))
q("dev", "Adjuvant gonadotropin‐releasing hormone analogues for the prevention of chemotherapy‐induced premature ovarian failure in premenopausal women",
  [("gonadotropin-releasing hormone", "gnrh"), ("premature ovarian failure", "ovarian failure", "ovarian insufficiency")])
q("dev", "Face‐to‐face interventions for informing or educating parents about early childhood vaccination",
  [("vaccination", "immunization"), ("parents", "education", "face-to-face")])
q("dev", "Non‐invasive positive pressure ventilation for prevention of complications after pulmonary resection in lung cancer patients",
  [("non-invasive positive pressure ventilation", "non-invasive ventilation", "noninvasive ventilation"), ("pulmonary resection", "lung cancer", "lung resection")], ("complications",))
q("dev", "Dental cavity liners for Class I and Class II resin‐based composite restorations",
  [("cavity liners", "dental liners"), ("composite restorations", "resin composite", "composite resins", "composite")], ("class",))
q("dev", "Antidepressants for insomnia in adults",
  [("antidepressants", "antidepressive agents"), ("insomnia",)], ("adults",))
q("dev", "Antistreptococcal interventions for guttate and chronic plaque psoriasis",
  [("psoriasis", "guttate"), ("streptococcal", "antistreptococcal", "antibiotics", "tonsillectomy")])
q("dev", "Blue‐light filtering intraocular lenses (IOLs) for protecting macular health",
  [("intraocular lenses", "iol", "blue-light filtering"), ("macular", "macular degeneration")], ("health",))
q("dev", "Cyclodestructive procedures for refractory glaucoma",
  [("cyclodestructive", "cyclophotocoagulation"), ("glaucoma",)])
q("dev", "Melatonin for the promotion of sleep in adults in the intensive care unit",
  [("melatonin",), ("sleep", "intensive care unit", "icu")], ("adults", "promotion"))
q("dev", "Non‐pharmacological interventions for treating chronic prostatitis/chronic pelvic pain syndrome",
  [("chronic prostatitis", "chronic pelvic pain syndrome", "prostatitis")])

# ---------------------------------------------------------------- synthetic: clinical questions (PICO)
q("synthetic", "Is metformin effective in reducing cancer risk in type 2 diabetes?",
  [("metformin",), ("cancer",)], ("risk", "effective"))
q("synthetic", "Effect of vitamin D supplementation on fracture risk in elderly women",
  [("vitamin d",), ("fracture", "fractures")], ("effect", "risk", "elderly", "women"))
q("synthetic", "Does early mobilisation after hip surgery reduce length of hospital stay?",
  [("early mobilisation", "early mobilization", "mobilisation"), ("hip surgery", "hip fracture", "hip arthroplasty")], ("length", "stay"))
q("synthetic", "Statins versus placebo for primary prevention of cardiovascular disease",
  [("statins", "hydroxymethylglutaryl-coa reductase inhibitors"), ("cardiovascular disease",)], ("placebo", "prevention"))
q("synthetic", "What is the efficacy of ketamine for treatment-resistant depression",
  [("ketamine",), ("treatment-resistant depression", "depression")], ("efficacy",))
q("synthetic", "Probiotics for prevention of antibiotic-associated diarrhoea in children",
  [("probiotics",), ("antibiotic-associated diarrhoea", "antibiotic-associated diarrhea", "diarrhoea", "diarrhea")], ("children", "prevention"))
q("synthetic", "Acupuncture compared with sham acupuncture for chronic low back pain",
  [("acupuncture",), ("low back pain", "back pain")], ("sham", "chronic"))
q("synthetic", "SGLT2 inhibitors and risk of diabetic ketoacidosis",
  [("sglt2 inhibitors", "sodium-glucose transporter 2 inhibitors", "sglt2"), ("diabetic ketoacidosis", "ketoacidosis")], ("risk",))
q("synthetic", "How effective is cognitive behavioural therapy for insomnia in older adults?",
  [("cognitive behavioural therapy", "cognitive behavioral therapy", "cbt"), ("insomnia",)], ("effective", "older", "adults"))
q("synthetic", "Mortality outcomes of transcatheter versus surgical aortic valve replacement",
  [("transcatheter aortic valve replacement", "tavr", "tavi", "transcatheter"), ("aortic valve", "surgical aortic valve replacement")], ("mortality", "outcomes"))
q("synthetic", "Tranexamic acid in postpartum haemorrhage",
  [("tranexamic acid",), ("postpartum haemorrhage", "postpartum hemorrhage")])
q("synthetic", "Exercise training for heart failure with preserved ejection fraction",
  [("exercise", "exercise training"), ("heart failure with preserved ejection fraction", "heart failure", "hfpef")], ("training",))
q("synthetic", "What are the side effects of long term proton pump inhibitor use?",
  [("proton pump inhibitor", "proton pump inhibitors", "ppi")], ("side", "effects", "long", "term", "use"))
q("synthetic", "Risk factors for surgical site infection after caesarean section",
  [("surgical site infection", "wound infection"), ("caesarean section", "cesarean section")], ("risk", "factors"))
q("synthetic", "Accuracy of procalcitonin for diagnosing sepsis in neonates",
  [("procalcitonin",), ("sepsis", "neonatal sepsis")], ("accuracy", "neonates"))

# ---------------------------------------------------------------- synthetic: model organisms and lab biology
q("synthetic", "Effect of high-fat diet on lifespan in Caenorhabditis elegans",
  [("caenorhabditis elegans", "c. elegans"), ("high-fat diet", "fat diet", "lipid")], ("effect", "lifespan"))
q("synthetic", "Does caloric restriction extend lifespan in yeast?",
  [("caloric restriction", "calorie restriction", "dietary restriction"), ("yeast", "saccharomyces")], ("extend",))
q("synthetic", "Circadian clock genes in Drosophila melanogaster",
  [("circadian", "circadian clock", "clock genes"), ("drosophila",)], ("genes",))
q("synthetic", "Arabidopsis thaliana root growth under drought stress",
  [("arabidopsis",), ("drought", "drought stress")], ("growth",))
q("synthetic", "How many days does it take for mouse embryonic stem cells to differentiate into cardiomyocytes",
  [("embryonic stem cells", "stem cells"), ("cardiomyocytes", "cardiac differentiation")], ("days", "take", "many", "mouse"))
q("synthetic", "gut microbiome changes in germ-free mice colonised with human faecal microbiota",
  [("microbiome", "microbiota"), ("germ-free", "faecal microbiota", "fecal microbiota transplantation")], ("changes", "mice"))
q("synthetic", "zebrafish model of fin regeneration and wnt signalling",
  [("zebrafish",), ("fin regeneration", "regeneration", "wnt")], ("model",))
q("synthetic", "CRISPR knockout of p53 in human organoids",
  [("crispr", "crispr-cas9", "knockout"), ("p53", "tp53")], ("human",))
q("synthetic", "How does temperature affect development time of Aedes aegypti larvae",
  [("aedes aegypti", "aedes"), ("temperature",)], ("time", "development"))
q("synthetic", "sucrose preference test in rats exposed to chronic stress",
  [("sucrose preference",), ("chronic stress", "stress")], ("test", "rats", "exposed"))
q("synthetic", "Wolbachia infection and cytoplasmic incompatibility in Drosophila simulans",
  [("wolbachia",), ("cytoplasmic incompatibility", "drosophila")], ("infection",))
q("synthetic", "Role of insulin signalling in Drosophila fat body metabolism",
  [("insulin", "insulin signalling", "insulin signaling"), ("drosophila", "fat body")], ("role", "metabolism"))
q("synthetic", "time course of axon regeneration after sciatic nerve crush in rats",
  [("axon regeneration", "nerve regeneration"), ("sciatic nerve",)], ("time", "course", "rats"))

# ---------------------------------------------------------------- synthetic: microbes, environment, agriculture
q("synthetic", "Biodegradation of glyphosate by soil bacteria",
  [("glyphosate",), ("biodegradation", "degradation", "soil bacteria", "bacteria")])
q("synthetic", "Pseudomonas putida degradation of toluene",
  [("pseudomonas putida", "pseudomonas"), ("toluene",)], ("degradation",))
q("synthetic", "microplastic ingestion by marine fish",
  [("microplastic", "microplastics"), ("fish", "marine fish")], ("ingestion",))
q("synthetic", "Heavy metal accumulation in rice grown on contaminated soil",
  [("heavy metal", "heavy metals", "cadmium", "arsenic"), ("rice", "oryza sativa")], ("accumulation", "grown"))
q("synthetic", "Effect of nitrogen fertiliser on wheat yield",
  [("nitrogen fertiliser", "nitrogen fertilizer", "nitrogen"), ("wheat",)], ("effect", "yield"))
q("synthetic", "Antibiotic resistance genes in hospital wastewater",
  [("antibiotic resistance genes", "antimicrobial resistance", "antibiotic resistance"), ("wastewater", "hospital wastewater")])
q("synthetic", "What is the half-life of chlorpyrifos in tropical soils?",
  [("chlorpyrifos",), ("soil", "soils")], ("half-life", "tropical"))
q("synthetic", "Mycorrhizal fungi and phosphorus uptake in maize",
  [("mycorrhizal fungi", "mycorrhiza", "arbuscular mycorrhizal"), ("phosphorus", "maize", "zea mays")], ("uptake",))
q("synthetic", "Bioremediation of crude oil spills using Bacillus subtilis",
  [("bioremediation", "crude oil", "oil spill"), ("bacillus subtilis", "bacillus")], ("using",))
q("synthetic", "Aflatoxin contamination of groundnuts in storage",
  [("aflatoxin", "aflatoxins"), ("groundnuts", "peanuts", "arachis")], ("storage", "contamination"))
q("synthetic", "neonicotinoid exposure and honey bee colony collapse",
  [("neonicotinoid", "neonicotinoids"), ("honey bee", "bees", "apis mellifera")], ("exposure", "collapse"))

# ---------------------------------------------------------------- synthetic: molecular, omics, bioinformatics
q("synthetic", "Single-cell RNA sequencing of human pancreatic islets in type 1 diabetes",
  [("single-cell rna sequencing", "single-cell", "scrna-seq"), ("pancreatic islets", "islets", "type 1 diabetes")])
q("synthetic", "Machine learning prediction of protein-ligand binding affinity",
  [("machine learning", "deep learning"), ("protein-ligand binding", "binding affinity")], ("prediction",))
q("synthetic", "BRCA1 mutations and ovarian cancer risk",
  [("brca1",), ("ovarian cancer",)], ("mutations", "risk"))
q("synthetic", "Role of microRNA-21 in hepatocellular carcinoma progression",
  [("microrna-21", "mir-21", "microrna"), ("hepatocellular carcinoma", "liver cancer")], ("role", "progression"))
q("synthetic", "Long-read sequencing for structural variant detection",
  [("long-read sequencing", "nanopore", "pacbio"), ("structural variant", "structural variants")], ("detection",))
q("synthetic", "AlphaFold accuracy for membrane protein structures",
  [("alphafold",), ("membrane protein", "membrane proteins")], ("accuracy", "structures"))
q("synthetic", "DNA methylation changes associated with ageing in blood",
  [("dna methylation", "methylation", "epigenetic clock"), ("ageing", "aging")], ("changes", "blood"))
q("synthetic", "Exosomes as biomarkers for early detection of pancreatic cancer",
  [("exosomes", "extracellular vesicles"), ("pancreatic cancer",)], ("biomarkers", "early", "detection"))

# ---------------------------------------------------------------- synthetic: public health, place, social
q("synthetic", "Prevalence of anaemia among adolescent girls in rural India",
  [("anaemia", "anemia"), ("adolescent girls", "adolescents")], ("prevalence", "rural", "india"))
q("synthetic", "Air pollution and childhood asthma in urban China",
  [("air pollution", "particulate matter"), ("asthma", "childhood asthma")], ("urban", "china"))
q("synthetic", "Barriers to HPV vaccine uptake among parents",
  [("hpv vaccine", "papillomavirus vaccines", "hpv vaccination"), ("parents",)], ("barriers", "uptake"))
q("synthetic", "Impact of COVID-19 lockdown on mental health of university students",
  [("covid-19", "lockdown"), ("mental health", "depression", "anxiety")], ("impact",))
q("synthetic", "Social media use and depressive symptoms in teenagers",
  [("social media",), ("depressive symptoms", "depression")], ("use", "teenagers"))
q("synthetic", "Cost-effectiveness of tuberculosis screening in migrants",
  [("tuberculosis",), ("screening", "migrants")], ("cost-effectiveness",))
q("synthetic", "Food insecurity and obesity in low-income households",
  [("food insecurity",), ("obesity",)], ("low-income", "households"))

# ---------------------------------------------------------------- synthetic: methods, engineering, physical sciences
q("synthetic", "Deep learning for diabetic retinopathy screening from fundus photographs",
  [("deep learning", "convolutional neural network"), ("diabetic retinopathy",)], ("screening", "photographs"))
q("synthetic", "Graphene oxide nanoparticles for drug delivery to tumours",
  [("graphene oxide", "graphene"), ("drug delivery",)], ("nanoparticles", "tumours"))
q("synthetic", "Lithium-ion battery degradation mechanisms at high temperature",
  [("lithium-ion battery", "lithium-ion batteries", "battery"), ("degradation",)], ("mechanisms", "temperature", "high"))
q("synthetic", "Natural language processing for adverse drug event detection in clinical notes",
  [("natural language processing", "nlp"), ("adverse drug event", "adverse drug events", "adverse drug reactions")], ("detection", "notes"))
q("synthetic", "Hydrogel scaffolds for cartilage tissue engineering",
  [("hydrogel", "hydrogels"), ("cartilage", "tissue engineering")], ("scaffolds",))
q("synthetic", "steps to perform chromatin immunoprecipitation sequencing",
  [("chromatin immunoprecipitation", "chip-seq")], ("steps", "perform"))
q("synthetic", "Optimal PCR annealing temperature for GC-rich templates",
  [("pcr", "polymerase chain reaction"), ("gc-rich",)], ("optimal", "temperature", "templates"))
q("synthetic", "How is Bradford assay used to measure protein concentration",
  [("bradford assay", "bradford"), ("protein concentration", "protein")], ("measure", "used"))

# ---------------------------------------------------------------- synthetic: awkward phrasing, typos, truncation
q("synthetic", "what happens to blood sugar levels when someone with diabetis eats bananas",
  [("blood sugar", "blood glucose"), ("banana", "bananas")], ("happens", "levels", "someone"))
q("synthetic", "Is there any link between coffee and parkinsons",
  [("coffee", "caffeine"), ("parkinson", "parkinsons", "parkinson's disease")], ("link",))
q("synthetic", "why do some people get migraines after eating chocolate",
  [("migraine", "migraines"), ("chocolate",)], ("people", "eating"))
q("synthetic", "turmeric curcumin anti inflammatory effects in arthritis patients",
  [("curcumin", "turmeric"), ("arthritis", "rheumatoid arthritis", "osteoarthritis")], ("effects", "patients"))
q("synthetic", "how much protein should athletes eat per day for muscle growth",
  [("protein", "dietary protein"), ("athletes", "muscle")], ("much", "day", "growth"))
q("synthetic", "best treatment for plantar fasciitis",
  [("plantar fasciitis",)], ("best", "treatment"))
q("synthetic", "effect of intermittent fasting on weight loss and insulin resistanc",
  [("intermittent fasting",), ("weight loss", "insulin resistance")], ("effect",))
q("synthetic", "does green tea reduce cholestrol",
  [("green tea", "catechins"), ("cholesterol", "cholestrol")], ("reduce",))
q("synthetic", "kidney stones and how much water you need to drink to prevent them",
  [("kidney stones", "nephrolithiasis"), ("water", "fluid intake")], ("much", "need", "drink", "prevent"))
q("synthetic", "mechanism of action of ivermectin against SARS-CoV-2",
  [("ivermectin",), ("sars-cov-2", "covid-19")], ("mechanism", "action"))
q("synthetic", "How long does immunity last after measles vaccination",
  [("measles",), ("vaccination", "immunity", "vaccine")], ("long", "last"))
q("synthetic", "what dose of aspirin is used for preeclampsia prevention in pregnant women",
  [("aspirin",), ("preeclampsia", "pre-eclampsia")], ("dose", "used", "prevention", "women"))
q("synthetic", "Comparison of the wild-type and mutant strains of E. coli in biofilm formation",
  [("escherichia coli", "e. coli"), ("biofilm",)], ("wild-type", "wild", "type", "comparison", "strains"))
q("synthetic", "time taken for wound healing in diabetic foot ulcers treated with honey",
  [("diabetic foot ulcer", "diabetic foot ulcers", "wound healing"), ("honey",)], ("time", "taken", "treated"))


def main() -> int:
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R))
    by = {}
    for r in R:
        by[r["source"]] = by.get(r["source"], 0) + 1
    print(f"{len(R)} questions -> {OUT} {by}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
