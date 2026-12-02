"""Allowlisted electronics formulas. No evaluation of user-supplied expressions."""
import argparse, json, re
import sympy as sp
import pint

U = pint.UnitRegistry()
DC = 'DC Electrical Circuit Analysis: A Practical Approach'
SEMI = 'Semiconductor Devices: Theory and Application, 2E'
# Each formula is defined by trusted code, never by generated executable text.
FORMULAS = {
 'current': ('V/R', {'V':'volt','R':'ohm'}, 'ampere', lambda V,R: V/R, [(DC,79)]),
 'voltage': ('I*R', {'I':'ampere','R':'ohm'}, 'volt', lambda I,R:I*R, [(DC,79)]),
 'resistance': ('V/I', {'V':'volt','I':'ampere'}, 'ohm', lambda V,I:V/I, [(DC,79)]),
 'power': ('V*I', {'V':'volt','I':'ampere'}, 'watt', lambda V,I:V*I, [(DC,40)]),
 'resistor_power': ('V^2/R', {'V':'volt','R':'ohm'}, 'watt', lambda V,R:V**2/R, [(DC,40),(DC,79)]),
 'series': ('R1+R2', {'R1':'ohm','R2':'ohm'}, 'ohm', lambda R1,R2:R1+R2, [(DC,77)]),
 'parallel': ('R1*R2/(R1+R2)', {'R1':'ohm','R2':'ohm'}, 'ohm', lambda R1,R2:R1*R2/(R1+R2), [(DC,112)]),
 'divider': ('V*R2/(R1+R2)', {'V':'volt','R1':'ohm','R2':'ohm'}, 'volt', lambda V,R1,R2:V*R2/(R1+R2), [(DC,83)]),
 'loaded_divider': ('V*Rp/(R1+Rp), Rp=R2*RL/(R2+RL)', {'V':'volt','R1':'ohm','R2':'ohm','RL':'ohm'}, 'volt', lambda V,R1,R2,RL:V*(R2*RL/(R2+RL))/(R1+R2*RL/(R2+RL)), [(DC,83),(DC,112)]),
 'rc': ('R*C', {'R':'ohm','C':'farad'}, 'second', lambda R,C:R*C, [(DC,275)]),
 'charge_voltage': ('V*(1-exp(-t/(R*C)))', {'V':'volt','R':'ohm','C':'farad','t':'second'}, 'volt', lambda V,R,C,t:V*(1-sp.exp(-t/(R*C))), [(DC,275),(DC,276)]),
 'discharge_voltage': ('V*exp(-t/(R*C))', {'V':'volt','R':'ohm','C':'farad','t':'second'}, 'volt', lambda V,R,C,t:V*sp.exp(-t/(R*C)), [(DC,275),(DC,276),(DC,278)]),
 'charge': ('C*V', {'C':'farad','V':'volt'}, 'coulomb', lambda C,V:C*V, [(DC,261)]),
 'energy': ('C*V^2/2', {'C':'farad','V':'volt'}, 'joule', lambda C,V:C*V**2/2, [(DC,262)]),
 'rl': ('L/R', {'L':'henry','R':'ohm'}, 'second', lambda L,R:L/R, [(DC,308)]),
 'kcl': ('Iin-I1-I2', {'Iin':'ampere','I1':'ampere','I2':'ampere'}, 'ampere', lambda Iin,I1,I2:Iin-I1-I2, [(DC,115)]),
 'kvl': ('Vsource-V1-V2', {'Vsource':'volt','V1':'volt','V2':'volt'}, 'volt', lambda Vsource,V1,V2:Vsource-V1-V2, [(DC,82)]),
 'led': ('(Vs-Vf)/I', {'Vs':'volt','Vf':'volt','I':'ampere'}, 'ohm', lambda Vs,Vf,I:(Vs-Vf)/I, [(SEMI,50),(DC,79),(DC,82)]),
 'bjt': ('beta*Ib', {'beta':'dimensionless','Ib':'ampere'}, 'ampere', lambda beta,Ib:beta*Ib, [(SEMI,94)])
}
NUM=r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
UNIT=r'(?:[kMmunpµμ]?(?:Ω|ohms?|V|A|F|H|W|s)|(?:kilo|mega|milli|micro|nano|pico)?(?:ohms?|volts?|amperes?|amps?|farads?|henrys?|henries|watts?|seconds?))'
ALIASES={'Ω':'ohm','µ':'u','μ':'u'}
def quantity(raw, unit):
    raw=str(raw).strip()
    m=re.fullmatch(f'({NUM})\\s*([A-Za-zΩµμ]*)',raw)
    if not m: raise ValueError('Use a number and a unit, e.g. 10 kΩ.')
    n, u=m.groups()
    if len(n)>40 or abs(float(n))>1e30: raise ValueError('Value out of range.')
    for a,b in ALIASES.items(): u=u.replace(a,b)
    u=u or unit
    if u=='dimensionless': factor=1 if unit=='dimensionless' else None
    else: factor=U.Quantity(1,u).to(unit).magnitude
    if factor is None: raise ValueError('Incorrect units.')
    return sp.Rational(n)*sp.Rational(str(factor))

def calculate(name, values):
    formula, units, unit, fn, sources=FORMULAS[name]
    if set(values)!=set(units): raise ValueError('Required inputs: '+', '.join(units))
    vals={k:quantity(values[k],u) for k,u in units.items()}
    for k,v in vals.items():
        if not v.is_real or not v.is_finite: raise ValueError('Non-finite input.')
        if units[k] in ('ohm','farad','henry','dimensionless') and v<=0: raise ValueError(k+' must be positive.')
        if k=='t' and v<0: raise ValueError('Time cannot be negative.')
    if name=='led' and (vals['Vs']<=vals['Vf'] or vals['I']<=0 or vals['Vf']<0): raise ValueError('Require Vs > Vf >= 0 and positive current.')
    if name=='resistance' and vals['I']==0: raise ValueError('Current cannot be zero.')
    symbols={k:sp.Symbol(k) for k in units}
    expr=fn(**symbols)
    exact=sp.simplify(expr.subs({symbols[k]:v for k,v in vals.items()}))
    if not exact.is_real or not exact.is_finite: raise ValueError('No finite real result.')
    # Check agreement between symbolic substitution and direct exact computation.
    if sp.simplify(exact-fn(**vals))!=0: raise ArithmeticError('Calculation consistency check failed.')
    return {'formula_id':name,'formula':formula,'inputs_si':{k:f'{v} {units[k]}' for k,v in vals.items()},'substitution':str(expr.subs({symbols[k]:v for k,v in vals.items()}, simultaneous=True)), 'exact':str(exact),'result':float(exact),'unit':unit,'calculation_verified':True,'sources':[{'title':b,'pdf_page':p} for b,p in sources]}

def from_question(q):
    """Narrow natural-language support; ambiguous questions return None."""
    low=q.casefold()
    if not re.search(r'\b(calculate|compute|find|determine|how much|what is)\b',low): return None
    if re.search(r'\b(formula|series|parallel|divider|mesh|nodal|loaded|diode|led|transistor|multiple|two|three|ac|charging|discharging|not|except|instead|if|or)\b',low): return None
    vals={}
    for m in re.finditer(f'(?<![\\w.])({NUM})\\s*({UNIT})(?![A-Za-zΩµμ])',q):
        raw=m.group(0)
        for k,u in [('V','volt'),('I','ampere'),('R','ohm'),('C','farad'),('L','henry')]:
            try: quantity(raw,u)
            except Exception: continue
            if k in vals: return None
            vals[k]=raw
            break
        else: return None
    if 'time constant' in low and set(vals)=={'R','C'}: name='rc'
    elif 'time constant' in low and set(vals)=={'R','L'}: name='rl'
    elif 'resistor' in low and set(vals)=={'V','R'} and 'power' in low and 'current' not in low: name='resistor_power'
    elif 'resistor' in low and set(vals)=={'V','R'} and 'current' in low and 'power' not in low: name='current'
    elif 'resistor' in low and set(vals)=={'I','R'} and 'voltage' in low: name='voltage'
    else: return None
    return calculate(name,vals)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--formula',choices=FORMULAS); p.add_argument('--values'); p.add_argument('--query'); a=p.parse_args()
    try:
        result=from_question(a.query) if a.query else calculate(a.formula,json.loads(a.values))
        if result is None: print('Unsupported or ambiguous question. Use explicit formula inputs.'); return
        print(json.dumps(result,indent=2,ensure_ascii=False))
    except (ValueError,KeyError,TypeError,pint.errors.PintError) as e: p.exit(2,str(e)+'\n')
if __name__=='__main__': main()
