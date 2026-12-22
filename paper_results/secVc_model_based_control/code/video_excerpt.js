// Seconds in the archived run. Both windows play at one simulated second per second.
export const regulation = [1, 8];
export const tracking = [20, 28];
export const cut = regulation[1] - regulation[0];
export const trialTime = (t) => (t < cut ? regulation[0] + t : tracking[0] + (t - cut));
