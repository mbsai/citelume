# Data files

`mesh_terms_2027.json.gz`: Medical Subject Headings (MeSH) 2027 descriptors from the U.S. National Library of
Medicine (`desc2027.xml`, https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/), reduced to one entry per
heading or entry term: lower-cased term (hyphens, commas and slashes as spaces) -> [descriptor UI, heading, first
letters of its tree numbers]. 31,218 descriptors, 246,853 terms. Used by services/concept_ner.py (protocol 2.10).
MeSH is produced by the NLM and used under its terms and conditions; this is not an NLM product.
