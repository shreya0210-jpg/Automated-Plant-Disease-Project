"""General guidance by disease keyword. Confirm products and doses with a local agriculture officer."""
RULES = [
 ("healthy", "No disease detected. Keep monitoring, water at the base and remove plant debris."),
 ("virus", "Viral disease: no spray cures it. Remove infected plants, disinfect tools and control insect vectors such as whiteflies."),
 ("greening", "Citrus greening has no cure. Get it confirmed, remove infected trees as advised and control psyllids."),
 ("spider_mite", "Spray the leaf undersides with water; if needed use an approved miticide or neem-based product."),
 ("bacterial", "Avoid overhead watering and handling wet plants. A registered copper-based bactericide may limit spread."),
 ("late_blight", "Act quickly: remove infected plants or leaves and apply a registered late-blight fungicide."),
 ("esca", "Prune out affected wood in dry weather and protect cuts; fungicide sprays have limited effect."),
 ("powdery", "Improve airflow; apply a registered sulfur or other powdery mildew fungicide."),
 ("leaf_scorch", "Remove infected leaves, avoid wetting foliage and use a registered fungicide if it spreads."),
]
DEFAULT = "Likely fungal disease: remove infected leaves, improve airflow and apply a registered fungicide for this crop."

def advise(label):
    return next((a for k,a in RULES if k in label.lower()), DEFAULT)
