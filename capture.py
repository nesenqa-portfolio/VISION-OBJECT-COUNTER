"""OpenCV template-assisted annotations, explicitly reviewed by the user."""
import cv2
import numpy as np

class TemplateFollow:
    def __init__(self,frame,box):
        x,y,X,Y=map(int,box); h,w=frame.shape[:2]
        x,X=sorted((max(0,min(w,x)),max(0,min(w,X))))
        y,Y=sorted((max(0,min(h,y)),max(0,min(h,Y))))
        if X-x<15 or Y-y<15: raise ValueError("El recuadro debe medir al menos 15 píxeles.")
        self.box=(x,y,X,Y)
        self.reference=cv2.cvtColor(frame[y:Y,x:X],cv2.COLOR_BGR2GRAY)
        if self.reference.std()<5: raise ValueError("Objeto sin textura suficiente: usa captura manual.")
    def update(self,frame):
        h,w=frame.shape[:2]; x,y,X,Y=self.box
        bw,bh=X-x,Y-y
        margin=max(45,int(max(bw,bh)*.9))
        l,t,r,b=max(0,x-margin),max(0,y-margin),min(w,X+margin),min(h,Y+margin)
        search=cv2.cvtColor(frame[t:b,l:r],cv2.COLOR_BGR2GRAY)
        best=None
        for scale in (.85,1.,1.15):
            tw=max(15,int(bw*scale)); th=max(15,int(bh*scale))
            if tw>search.shape[1] or th>search.shape[0]: continue
            template=cv2.resize(self.reference,(tw,th))
            result=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
            _,score,_,loc=cv2.minMaxLoc(result)
            if best is None or score>best[0]:
                xx,yy=l+loc[0],t+loc[1]
                best=(score,(xx,yy,xx+tw,yy+th))
        if best is None or best[0]<.62: return None
        self.box=best[1]
        return self.box,best[0]
