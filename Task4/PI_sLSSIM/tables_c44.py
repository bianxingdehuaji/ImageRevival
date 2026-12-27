from report_c44_bridge import read,KEYS,REAL,SIM,M
r=read('bridge.json')
def fmt(x):
 return f'{x:.5f}'
def ci(t,i=0):
 return f"{t['mean'][i]:+.5f} [{t['ci'][0][i]:+.5f}, {t['ci'][1][i]:+.5f}]"
def table(header,lines):
 print('| '+' | '.join(header.split('/'))+' |')
 print('|'+''.join('---|' for k in header.split('/')))
 for x in lines:print('| '+' | '.join(map(str,x))+' |')
 print()
print('### Table 1A · Native reconstruction metrics\n')
table('Condition/Model/PSNR dB/SSIM/Pearson/HF15/HF22/WF-RSE ↓',
[[split+' '+str(n),k,*map(fmt,r[split]['methods'][k]['original']['mean'])] for split,n in [('val',34),('stress',16)] for k in KEYS])
print('### Table 1B · Matched-DC simulated pairs, 900 photons\n')
table('Target/Model/Original cosine/Reverse/DC/Original projection/Original − DC cosine [95% CI]',
[[name+' 12',k,*[fmt(t[m]['mean'][0]) for m in ('original','reverse','dc')],fmt(t['original']['mean'][1]),ci(t['d_dc'])] for name,s in zip(['Same axis','Off axis'],SIM) for k,t in r[s]['methods'].items()])
print('### Table 1C · Fixed-carrier interventions on measured exposures\n')
for j,band in enumerate(['HF15','HF22']):
 print('**'+band+'**\n')
 table('Cohort/Model/Original/Reverse/DC/Original − reverse [95% CI]/Original − DC [95% CI]',
 [[s+' '+str(n),k,*[fmt(t[m]['mean'][j]) for m in ('original','reverse','dc')],ci(t['d_reverse'],j),ci(t['d_dc'],j)] for s,n in REAL.items() for k,t in r[s]['methods'].items()])
print('### Table 1D · C20 paired differences of margins\n')
table('Left minus right/HF15 reversal/HF15 DC/HF22 reversal/HF22 DC',
[[k,*[ci(t[m],j) for j in (0,1) for m in ('d_reverse','d_dc')]] for k,t in r['C20']['paired'].items()])
print('### Table 2A · Stress input statistics\n')
f=read('factorial.json')
table('Wiener input/Mean/SD/p99/Maximum/Tail compression proxy/Saturated fraction',
[[k,*[f'{z:.6f}' for z in x['mean'][:6]]] for k,x in f['inputs'].items()])
print('### Table 2B · Frozen normalization and carrier exchange\n')
table('Backend/Condition/PSNR [95% CI]/HF22 [95% CI]',[[k,m,ci(t),ci(t,1)] for k,grp in f['methods'].items() for m,t in grp.items()])
print('### Table 2C · Three-factor sensitivity analysis\n')
table('Two minus source/Term/PSNR [95% CI]/HF22 [95% CI]',[[k,m,ci(t),ci(t,1)] for k,grp in read('exchange.json').items() for m,t in grp['effects'].items()])
print('### Table 3 · Orientation weights and frozen exchanges\n')
w=read('orientation.json')
table('Photons/Condition/Target coherence/Mean other coherence/Target coefficient/Share before clipping/Share after clipping',
[[ph,k,*[fmt(t['mean'][j]) for j in (4,2,3,1,0)]] for ph,v in w.items() for k,t in v['diag'].items()])
table('Photons/Contrast or condition/Cosine [95% CI]/Projection [95% CI]',
[[ph,k,ci(t),ci(t,1)] for ph,v in w.items() for k,t in dict(**v['scores'],**{m:v[m] for m in ['gap','weight_effect','remaining']}).items()])
print('### Table S1 · Frozen primary checkpoints\n')
table('Input/Seed/Run/Weight SHA-256',[[k,M["models"][str(i)]["seed"],i,M['models'][str(i)]['sha']] for k,ids in M['runs'].items() for i in ids])
