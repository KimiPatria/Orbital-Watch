/** Plain-language definitions for the console's jargon, shown by <Term> (ui.tsx)
 * on hover or focus. Short on purpose: one or two sentences, no new jargon. */
export const GLOSSARY = {
  pc: "Probability of collision for this pass, from the predicted miss and how uncertain both positions are. "
    + "Operators commonly plan an avoidance burn around 1 in 10,000 (1e-4).",
  tca: "Time of closest approach: the moment the two objects are nearest each other.",
  miss: "Predicted distance between the two objects at closest approach. Public orbit data is good to about a kilometre.",
  speed: "How fast the two objects approach each other. Crossings in low orbit are typically 7 to 15 km/s.",
  hbr: "Hard-body radius: both objects' sizes combined into one circle. A hit means their centres pass closer than this.",
  rsw: "Radial (up and down), along-track (ahead or behind along the orbit) and cross-track (sideways). "
    + "Position errors are largest along-track.",
  sigma: "1σ (one sigma): the typical size of a position error. The true position is within 1σ about 68% of the time.",
  tle: "Two-line element set: the public, compact description of an orbit, published for every tracked object. "
    + "It carries no error bars, which is why this console models them.",
  tle_age: "How old the orbit data is at closest approach. Older data means larger position errors.",
  pc_band: "Pc recomputed at each end of the model's calibrated uncertainty range: how far the number could move.",
  ellipsoid: "The region the satellite is probably in. Bigger means less sure.",
  plane: "The flat slice through closest approach, square to the direction the objects meet. Pc is the share of "
    + "the combined uncertainty that falls inside the hard-body circle there.",
  v2: "The default uncertainty model. It learns from each object's orbit-data history how large its position "
    + "error tends to be, with its coverage measured on held-out data.",
  pigat: "A second uncertainty model: a graph neural network that also looks at neighbouring objects. "
    + "Typically tighter in low orbit, looser in geostationary orbit.",
  coverage: "How often the true position really falls inside a model's error region, measured on data the model never saw.",
  watch: "Watch line: a Pc of 1 in a million (1e-6) or a miss under 5 km. Worth keeping an eye on.",
  alert: "Alert line: a Pc of 1 in 10,000 (1e-4) or a miss under 1 km. The console writes a briefing.",
  drag: "Steering without thrusters: turning more or less area into the thin airflow changes the drag, which "
    + "slowly shifts the satellite along its orbit.",
  maneuver: "A detected burn: a jump in the orbit data that natural forces do not explain. A burn after the data "
    + "was taken makes the prediction out of date.",
  bstar: "B*: the drag term in orbit data. Larger means the object slows faster in the upper atmosphere.",
  superseded: "The same pass screened again from fresher orbit data. Only the latest screening is shown.",
  leo: "Low Earth orbit: up to about 2,000 km. Crowded, fast, and shaped by atmospheric drag.",
  geo: "Geostationary orbit: about 35,786 km up, where a satellite keeps pace with Earth's rotation.",
} as const;

export type TermKey = keyof typeof GLOSSARY;
