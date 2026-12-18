// A real source binds the dragon once, from a fresh admitted measurement.
// Lives only on the display path. Normal short losses are not new sessions.
export class OpticalDisplayReady {
  #bound=false;
  #after=-Infinity;
  get bound(){return this.#bound;}
  reset(after){this.#bound=false;this.#after=Number.isFinite(after)?after:-Infinity;}
  visible({enabled,capture,hold,live,stamp,lastFull,guide,edge}) {
    if(!hold)return false;
    if(!enabled||!capture)return true;
    const now=stamp,t=lastFull?.t;
    if(!this.#bound&&live&&guide&&edge===t&&Number.isFinite(t)&&t>this.#after&&Number.isFinite(now)&&now>=t&&now-t<=100)
      this.#bound=true;
    return this.#bound;
  }
}
