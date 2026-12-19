import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.distance import pdist
import sys

OUT = Path("resultados")
FIG = Path("figuras")
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
MIN_AREA = 200
K_OPEN = cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))
K_CLOSE = cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3))
METHODS = ("Otsu", "Adaptativo")
DESC = ["area_contorno","perimetro","circularidad","solidez","razon_ejes"]

def read(sample):
    img=cv.imread(f"{sample}.png", cv.IMREAD_COLOR)
    assert img is not None and img.shape == (800,1000,3) and img.dtype==np.uint8
    return img

def components(mask):
    return cv.connectedComponentsWithStats(mask, connectivity=8)

def segment(img, method):
    gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    smooth=cv.GaussianBlur(gray,(5,5),0)
    if method=="Otsu":
        threshold,initial=cv.threshold(smooth,0,255,cv.THRESH_BINARY_INV+cv.THRESH_OTSU)
        intensity=smooth
    else:
        # El cierre de gran escala estima el fondo claro sin los poros.
        bg=cv.morphologyEx(smooth,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(101,101)))
        intensity=np.clip(smooth.astype(np.float32)-bg.astype(np.float32)+180,0,255).astype(np.uint8)
        initial=cv.adaptiveThreshold(intensity,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,151,12)
        threshold=np.nan
    opened=cv.morphologyEx(initial,cv.MORPH_OPEN,K_OPEN)
    cleaned=cv.morphologyEx(opened,cv.MORPH_CLOSE,K_CLOSE)
    n,labels,stats,centers=components(cleaned)
    final=np.zeros_like(cleaned)
    rejected_border=rejected_size=0
    for i in range(1,n):
        x,y,w,h,a=stats[i]
        if x==0 or y==0 or x+w==gray.shape[1] or y+h==gray.shape[0]:
            rejected_border+=1
        elif a<MIN_AREA:
            rejected_size+=1
        else:
            final[labels==i]=255
    counts=dict(inicial=components(initial)[0]-1,apertura=components(opened)[0]-1,
                cierre=n-1,descartes_borde=rejected_border,descartes_tamano=rejected_size,
                final=components(final)[0]-1,umbral_otsu=threshold)
    edges=cv.Canny(smooth,50,100)
    return dict(gray=gray,smooth=smooth,intensity=intensity,initial=initial,opened=opened,
                cleaned=cleaned,final=final,edges=edges,counts=counts)

def describe(final, img, sample, method):
    n,lab,stats,centers=components(final)
    rows=[]; overlay=img.copy()
    for i in range(1,n):
        x,y,w,h,pixels=map(int,stats[i])
        part=np.uint8(lab==i)*255
        contours,_=cv.findContours(part,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
        cnt=max(contours,key=cv.contourArea)
        area=cv.contourArea(cnt); p=cv.arcLength(cnt,True)
        hull=cv.convexHull(cnt); convex=cv.contourArea(hull)
        major=minor=ratio=angle=ecc=np.nan
        if len(cnt)>=5:
            center,axes,a=cv.fitEllipse(cnt)
            minor,major=sorted(axes)
            if minor>0 and major>0:
                ratio=major/minor; ecc=np.sqrt(1-(minor/major)**2)
                # ángulo del primer eje de OpenCV; convertir a eje mayor, módulo 180
                angle=(a+(90 if axes[1]>axes[0] else 0))%180
        cx,cy=centers[i]; ident=f"{sample}-{method}-{i:03d}"
        rows.append(dict(muestra=sample,metodo=method,ID=ident,x=cx,y=cy,area_pixeles=pixels,
                         area_contorno=area,perimetro=p,circularidad=4*np.pi*area/p**2 if p else np.nan,
                         solidez=area/convex if convex else np.nan,razon_ejes=ratio,
                         x_rect=x,y_rect=y,w_rect=w,h_rect=h,area_rect=w*h,area_convexa=convex,
                         excentricidad=ecc,diametro_equivalente=np.sqrt(4*area/np.pi),
                         extension=area/(w*h),feret_max=pdist(hull.reshape(-1,2)).max() if len(hull)>1 else 0,
                         eje_mayor=major,eje_menor=minor,orientacion=angle,
                         compacidad=p**2/(4*np.pi*area) if area else np.nan,alargado=ratio>=1.8))
        cv.drawContours(overlay,[cnt],-1,(0,210,0),2)
        cv.rectangle(overlay,(x,y),(x+w-1,y+h-1),(255,180,0),1)
        cv.circle(overlay,(round(cx),round(cy)),3,(0,0,255),-1)
        cv.putText(overlay,ident,(x,max(12,y-3)),cv.FONT_HERSHEY_SIMPLEX,.37,(0,0,255),1,cv.LINE_AA)
    return pd.DataFrame(rows),overlay

def metric(df,mask):
    n=len(df); k=int(df.alargado.sum()) if n else 0
    prop=100*k/n if n else 0
    return dict(validos=n,alargados=k,cobertura=100*cv.countNonZero(mask)/800000,
                porcentaje_alargados=prop,revisar="Sí" if prop>=40 else "No",
                ejes_no_validos=int(df.razon_ejes.isna().sum()) if n else 0)

def validation(mask, ref):
    pred=mask[:400,:500]>0; truth=ref>0
    tp=int((pred&truth).sum()); fp=int((pred&~truth).sum()); fn=int((~pred&truth).sum())
    colors=np.zeros((*pred.shape,3),np.uint8)
    colors[pred&truth]=(30,190,90); colors[pred&~truth]=(230,70,60); colors[~pred&truth]=(50,120,245)
    return dict(IoU=tp/(tp+fp+fn),TP=tp,FP=fp,FN=fn),colors

def write_image(path,img):
    assert cv.imwrite(str(path),img)

def show_panel(img,r,overlay,sample,method):
    inputs=[r["intensity"],r["initial"],r["opened"],r["cleaned"],r["edges"],r["final"],cv.cvtColor(overlay,cv.COLOR_BGR2RGB)]
    titles=["Intensidad de entrada","Máscara inicial","Apertura","Cierre / depurada","Canny","Máscara final","Objetos válidos"]
    fig,axs=plt.subplots(2,4,figsize=(14,7))
    for ax,t,data in zip(axs.flat,titles,inputs):
        ax.imshow(data,cmap="gray",vmin=0,vmax=255); ax.set_title(t); ax.axis("off")
    axs.flat[-1].axis("off")
    fig.suptitle(f"{sample} · {method}"); fig.tight_layout()
    fig.savefig(FIG/f"proceso_{sample}_{method}.png",dpi=140); plt.show(); plt.close(fig)
    for k in ["intensity","initial","opened","cleaned","edges","final"]:
        write_image(OUT/f"{sample}_{method}_{k}.png",r[k])
    write_image(OUT/f"{sample}_{method}_overlay.png",overlay)
    # Contraste sobre imagen de Canny (rojo) vs contornos (verde); amarillo = coincidencia.
    base=(img.astype(np.float32)*.65).astype(np.uint8)
    contours,_=cv.findContours(r["final"],cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
    cm=np.zeros_like(r["final"]); cv.drawContours(cm,contours,-1,255,1)
    e=r["edges"]>0; c=cm>0
    base[e]=(0,0,255);base[c]=(0,255,0);base[e&c]=(0,255,255)
    write_image(OUT/f"{sample}_{method}_canny_contornos.png",base)
    fig,ax=plt.subplots(figsize=(10,6));ax.imshow(cv.cvtColor(base,cv.COLOR_BGR2RGB));ax.set_title("Canny rojo · contorno verde · coincidencia amarilla");ax.axis("off");plt.show();plt.close(fig)

if __name__=="__main__":
    ref=cv.imread("referencia_A.png",0)
    for m in METHODS:
        a=read("A");r=segment(a,m);df,ov=describe(r["final"],a,"A",m)
        print(m,r["counts"],validation(r["final"],ref)[0],metric(df,r["final"]))
