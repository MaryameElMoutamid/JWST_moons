#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
from astropy.visualization import astropy_mpl_style
plt.style.use(astropy_mpl_style)
from astropy.utils.data import get_pkg_data_filename
from astropy.io import fits
import scipy as sp
import scipy.ndimage as ndimage
import scipy.optimize as opt
import csv
#!pip install astroquery
from astropy.time import Time
from jwst import datamodels
from astroquery.jplhorizons import Horizons
import astropy.units as u
import scipy.ndimage as ndimage
from astropy.wcs import WCS
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.interpolate import LinearNDInterpolator


# In[2]:


def gauss(x, a,cen,width,off):
    return off+a*(np.exp(-(x-cen)**2/2/width**2))

def radepred(lon,time):
    tepoch=Time('1986-01-16T12:00:00',format='isot')
    jdref=tepoch.jd
    f=lon-(307.079+1.3632575*(time-jdref))
    
    return 51149.929-405.894*np.cos(f*np.pi/180)

def Uranus_jwstnav_align_ring(image_file, xoff, yoff,disp=None, vmax=None, imwidth=None, 
                   reproj=None, savefile=None, saveimg=None, twist=None, filter=None, vmax2=None):

    #Read image_file and get relevant parameters from header
    hdul=fits.open(image_file)
    hdr=hdul[1].header
    ima=fits.getdata(image_file, ext=1).astype(float)
    ni=len(ima[:,0,0])
    npix1=len(ima[0,:,0])
    npix2=len(ima[0,:,0])
    imx=np.nanmedian(ima,axis=0) 
    tstart=(hdr['MJD-BEG'])
    tend=(hdr['MJD-END'])        
    etime=(hdr['MJD-AVG'])
    jd = etime + 2400000.5
    jdstart = tstart + 2400000.5
    jdend = tend + 2400000.5
    t = Time(jd, format='jd')
    utc = t.to_datetime()
    jd_tdb=t.tdb.jd
    #print(utc)
    #tepoch=Time('1986-01-16T12:00:00',format='isot')
    #jdref=tepoch.jd
    #print(jd,jdref)
    f = fits.open(image_file)
    w = WCS(f[1], naxis=2)
    naxis1=hdr['NAXIS1']
    naxis2=hdr['NAXIS2']
    x = np.arange(naxis1)-xoff
    y = np.arange(naxis2)-yoff
    X, Y = np.meshgrid(x,y)
    ras1, decs1 = w.wcs_pix2world(X, Y, 0)
    model = datamodels.open(image_file)
    detector_to_world = model.meta.wcs.get_transform('detector', 'world')
    ras1, decs1 = detector_to_world(X, Y)
    
    #generate arrays of pixel indices
    xar=np.zeros([npix2,npix1])
    yar=np.zeros([npix2,npix1])
    for i in range(npix1):
        xar[:,i]=1.0*i
        yar[:,i]=np.linspace(0,npix2-1,npix2)
        
    #Compute pixel coordinates of uranus, its pole and the moons    
    upole={'lon': 0.00 * u.deg, 'lat': 90.0 * u.deg, 'elevation': 0 * u.km, 'body': 799}
                  

    #Compute radius and longitude of each pixel in the ringplane
    obj = Horizons(id=799, location='500@-170', epochs=jd_tdb)  
    vecs=obj.vectors()
    eph=obj.ephemerides(extra_precision=True)
    raref=eph['RA']
    raref=raref[0]
    decref=eph['DEC']
    decref=decref[0]
    uradist=vecs['range']  
    #print(raref,decref)
    obj2 = Horizons(id=upole, location='500@-170', epochs=jd_tdb)
    vecs2=obj2.vectors()
    eph2=obj2.ephemerides(extra_precision=True)
    raref2=eph2['RA']
    raref2=raref2[0]
    decref2=eph2['DEC']
    decref2=decref2[0]
    #print(raref2,decref2)
    pos1=[vecs['x'],vecs['y'],vecs['z']]
    pos2=[vecs2['x'],vecs2['y'],vecs2['z']]
    pos1=np.array(pos1)
    pos2=np.array(pos2)
    pos1=pos1[:,0]
    pos2=pos2[:,0]
    rho1=pos1/np.sqrt(pos1[0]**2+pos1[1]**2+pos1[2]**2)
    rho2=pos2/np.sqrt(pos2[0]**2+pos2[1]**2+pos2[2]**2)
    dpos=pos2-pos1
    rhod=dpos/np.sqrt(dpos[0]**2+dpos[1]**2+dpos[2]**2)
    rhox=np.zeros(3)
    rhox[0]=1/np.sqrt(1+rhod[0]**2/rhod[1]**2)
    rhox[1]=-rhod[0]/rhod[1]/np.sqrt(1+rhod[0]**2/rhod[1]**2)
    rhoy=np.zeros(3)
    rhoy[0]=(rho1[1]*rhod[2]-rho1[2]*rhod[1])
    rhoy[1]=(rho1[2]*rhod[0]-rho1[0]*rhod[2])
    rhoy[2]=(rho1[0]*rhod[1]-rho1[1]*rhod[0])
    rhoz=rhoy/np.sqrt(rhoy[0]**2+rhoy[1]**2+rhoy[2]**2)
    lobs=np.arccos(rhox[0]*rhoz[0]+rhox[1]*rhoz[1])*180/np.pi+270
    #Rough estimate of inertial longitude of observer, seems off a few degrees from PDS 113024
    Bobs=90-np.arccos(np.abs(rho1[0]*rhod[0]+rho1[1]*rhod[1]+rho1[2]*rhod[2]))*180/np.pi
    Bobs=np.array(Bobs)
    print(utc, Bobs,lobs)
    print(raref,decref,raref2,decref2)
    #Bobs=np.arctan(np.tan(24973/25559*eph['PDObsLat']*np.pi/180))*180/np.pi
    #Bsun=np.arctan(np.tan(24973/25559*eph['PDSunLat']*np.pi/180))*180/np.pi
    #lobs=360-eph['PDObsLon']
    #lsun=360-eph['PDObsLon']
    dras=(ras1-raref)*np.cos(decs1*np.pi/180)*np.pi/180
    ddecs=(decs1-decref)*np.pi/180
    drap=(raref2-raref)*np.cos(decref2*np.pi/180)*np.pi/180
    ddecp=(decref2-decref)*np.pi/180
    rotang=np.arctan2(drap,ddecp)*180/np.pi
    print(rotang)
    drax=(dras)*np.cos(rotang*np.pi/180)-(ddecs)*np.sin(rotang*np.pi/180)
    ddecx=(dras)*np.sin(rotang*np.pi/180)+(ddecs)*np.cos(rotang*np.pi/180)
    lar=-np.arctan2(drax,ddecx/np.sin(Bobs*np.pi/180))*180/np.pi
    rar=np.sqrt((drax)**2+((ddecx)/np.sin(Bobs*np.pi/180))**2)*uradist*1.496e8
    lar=np.mod(lar+lobs+720,360)
    xxar=rar*np.cos(lar*np.pi/180)
    yyar=rar*np.sin(lar*np.pi/180)
    foor=(rar<100e3)
    interpx = CloughTocher2DInterpolator(list(zip(rar[foor], lar[foor])), xar[foor])
    interpy = CloughTocher2DInterpolator(list(zip(rar[foor], lar[foor])), yar[foor])
    xcen=np.mean(xar[(rar==np.nanmin(rar))])
    ycen=np.mean(yar[(rar==np.nanmin(rar))])
    

    nlo=144
    dl=5
    lonf=np.zeros(nlo)
    radf=np.zeros(nlo)
    radfp=np.zeros(nlo)
    xf=np.zeros(nlo)
    yf=np.zeros(nlo)
    xfp=np.zeros(nlo)
    yfp=np.zeros(nlo)

    for i in range(0,nlo):
        lonf[i]=(i+0.5)*360/nlo 
        dlx=np.mod(lar-lonf[i]+720+180,360)-180
        foo=(np.abs(dlx) < dl/2) & np.isfinite(imx) & (np.abs(rar-50e3)<5e3) & (imx<1e3)
        if len(imx[foo])>10:
            imxx=imx[foo]
            rax=rar[foo]
            foo=np.argsort(rax)
            ray=rax[foo]
            imy=imxx[foo]
            imy=imy-np.nanmin(imy)
            foox=imy>0.5*np.nanmax(imy)
            raz=ray[foox]
            imz=imy[foox]
            initial_guess=[np.max(imz),50e3,500,0]
            try:
                popt, pcov = opt.curve_fit(gauss, raz,imz, p0=initial_guess,
                                      bounds=((0,45e3,2,-100),(np.inf,55e3,2e3,100)))        
            except:
                popt=np.zeros(4)
            radf[i]=popt[1]
            radfp[i]=radepred(lonf[i]+180,jd) #180 degrees added arbitrarily to fit.
            xfp[i]=interpx(radfp[i],lonf[i])
            yfp[i]=interpy(radfp[i],lonf[i])
            xf[i]=interpx(radf[i],lonf[i])
            yf[i]=interpy(radf[i],lonf[i])
        #plt.plot(raz,imz)
        #print(popt)
        #plt.show()

        
        
    if disp != None:     
        plt.figure(figsize=[20,20])
        plt.imshow(imx, vmin=0, vmax=vmax, cmap='gray')
        plt.contour(rar, colors='green', linestyles='dashed',
                    levels=[42234,44718,45661,47627,48300,51149.])
        plt.plot(xf,yf, 'co')
        plt.plot(xfp,yfp, 'go')
        plt.xlim([xcen-imwidth,xcen+imwidth])
        plt.ylim([ycen+imwidth,ycen-imwidth])
        plt.show()
        plt.plot(lonf,radf)
        plt.plot(lonf,radfp)
        plt.show()
    foo=(np.abs(radf-50e3)<5e3)
    xshift=xoff-2*(np.mean(xfp[foo])-np.mean(xf[foo])) #Factor of 2 based on inspection with data.
    yshift=yoff-2*(np.mean(yfp[foo])-np.mean(yf[foo]))
    return(xshift,yshift)


# In[3]:


def gauss2(x, a,cen,width,off,slope):
    return off+slope*x+a*(np.exp(-(x-cen)**2/2/width**2))

def rad5pred(lon,time):
    tepoch=Time('1986-01-16T12:00:00',format='isot')
    jdref=tepoch.jd
    f=lon-(176.8+2.6715756*(time-jdref))
    
    return 42234.893#-80.237*np.cos(f*np.pi/180)

def Uranus_jwstnav_align_ring5(image_file, xoff, yoff,disp=None, vmax=None, imwidth=None, 
                   reproj=None, savefile=None, saveimg=None, twist=None, filter=None, vmax2=None):

    #Read image_file and get relevant parameters from header
    hdul=fits.open(image_file)
    hdr=hdul[1].header
    ima=fits.getdata(image_file, ext=1).astype(float)
    ni=len(ima[:,0,0])
    npix1=len(ima[0,:,0])
    npix2=len(ima[0,:,0])
    imx=np.nanmedian(ima,axis=0) 
    tstart=(hdr['MJD-BEG'])
    tend=(hdr['MJD-END'])        
    etime=(hdr['MJD-AVG'])
    jd = etime + 2400000.5
    jdstart = tstart + 2400000.5
    jdend = tend + 2400000.5
    t = Time(jd, format='jd')
    utc = t.to_datetime()
    jd_tdb=t.tdb.jd
    #print(utc)
    #tepoch=Time('1986-01-16T12:00:00',format='isot')
    #jdref=tepoch.jd
    #print(jd,jdref)
    f = fits.open(image_file)
    w = WCS(f[1], naxis=2)
    naxis1=hdr['NAXIS1']
    naxis2=hdr['NAXIS2']
    x = np.arange(naxis1)-xoff
    y = np.arange(naxis2)-yoff
    X, Y = np.meshgrid(x,y)
    ras1, decs1 = w.wcs_pix2world(X, Y, 0)
    model = datamodels.open(image_file)
    detector_to_world = model.meta.wcs.get_transform('detector', 'world')
    ras1, decs1 = detector_to_world(X, Y)
    
    #generate arrays of pixel indices
    xar=np.zeros([npix2,npix1])
    yar=np.zeros([npix2,npix1])
    for i in range(npix1):
        xar[:,i]=1.0*i
        yar[:,i]=np.linspace(0,npix2-1,npix2)
        
    #Compute pixel coordinates of uranus, its pole and the moons    
    upole={'lon': 0.00 * u.deg, 'lat': 90.0 * u.deg, 'elevation': 0 * u.km, 'body': 799}
                  

    #Compute radius and longitude of each pixel in the ringplane
    obj = Horizons(id=799, location='500@-170', epochs=jd_tdb)  
    vecs=obj.vectors()
    eph=obj.ephemerides(extra_precision=True)
    raref=eph['RA']
    raref=raref[0]
    decref=eph['DEC']
    decref=decref[0]
    uradist=vecs['range']  
    #print(raref,decref)
    obj2 = Horizons(id=upole, location='500@-170', epochs=jd_tdb)
    vecs2=obj2.vectors()
    eph2=obj2.ephemerides(extra_precision=True)
    raref2=eph2['RA']
    raref2=raref2[0]
    decref2=eph2['DEC']
    decref2=decref2[0]
    #print(raref2,decref2)
    pos1=[vecs['x'],vecs['y'],vecs['z']]
    pos2=[vecs2['x'],vecs2['y'],vecs2['z']]
    pos1=np.array(pos1)
    pos2=np.array(pos2)
    pos1=pos1[:,0]
    pos2=pos2[:,0]
    rho1=pos1/np.sqrt(pos1[0]**2+pos1[1]**2+pos1[2]**2)
    rho2=pos2/np.sqrt(pos2[0]**2+pos2[1]**2+pos2[2]**2)
    dpos=pos2-pos1
    rhod=dpos/np.sqrt(dpos[0]**2+dpos[1]**2+dpos[2]**2)
    rhox=np.zeros(3)
    rhox[0]=1/np.sqrt(1+rhod[0]**2/rhod[1]**2)
    rhox[1]=-rhod[0]/rhod[1]/np.sqrt(1+rhod[0]**2/rhod[1]**2)
    rhoy=np.zeros(3)
    rhoy[0]=(rho1[1]*rhod[2]-rho1[2]*rhod[1])
    rhoy[1]=(rho1[2]*rhod[0]-rho1[0]*rhod[2])
    rhoy[2]=(rho1[0]*rhod[1]-rho1[1]*rhod[0])
    rhoz=rhoy/np.sqrt(rhoy[0]**2+rhoy[1]**2+rhoy[2]**2)
    lobs=np.arccos(rhox[0]*rhoz[0]+rhox[1]*rhoz[1])*180/np.pi+270
    #Rough estimate of inertial longitude of observer, seems off a few degrees from PDS 113024
    Bobs=90-np.arccos(np.abs(rho1[0]*rhod[0]+rho1[1]*rhod[1]+rho1[2]*rhod[2]))*180/np.pi
    Bobs=np.array(Bobs)
    print(utc, Bobs,lobs)
    print(raref,decref,raref2,decref2)
    #Bobs=np.arctan(np.tan(24973/25559*eph['PDObsLat']*np.pi/180))*180/np.pi
    #Bsun=np.arctan(np.tan(24973/25559*eph['PDSunLat']*np.pi/180))*180/np.pi
    #lobs=360-eph['PDObsLon']
    #lsun=360-eph['PDObsLon']
    dras=(ras1-raref)*np.cos(decs1*np.pi/180)*np.pi/180
    ddecs=(decs1-decref)*np.pi/180
    drap=(raref2-raref)*np.cos(decref2*np.pi/180)*np.pi/180
    ddecp=(decref2-decref)*np.pi/180
    rotang=np.arctan2(drap,ddecp)*180/np.pi
    print(rotang)
    drax=(dras)*np.cos(rotang*np.pi/180)-(ddecs)*np.sin(rotang*np.pi/180)
    ddecx=(dras)*np.sin(rotang*np.pi/180)+(ddecs)*np.cos(rotang*np.pi/180)
    lar=-np.arctan2(drax,ddecx/np.sin(Bobs*np.pi/180))*180/np.pi
    rar=np.sqrt((drax)**2+((ddecx)/np.sin(Bobs*np.pi/180))**2)*uradist*1.496e8
    lar=np.mod(lar+lobs+720,360)
    xxar=rar*np.cos(lar*np.pi/180)
    yyar=rar*np.sin(lar*np.pi/180)
    foor=(rar<100e3)
    interpx = CloughTocher2DInterpolator(list(zip(rar[foor], lar[foor])), xar[foor])
    interpy = CloughTocher2DInterpolator(list(zip(rar[foor], lar[foor])), yar[foor])
    xcen=np.mean(xar[(rar==np.nanmin(rar))])
    ycen=np.mean(yar[(rar==np.nanmin(rar))])
    

    nlo=144
    dl=5
    lonf=np.zeros(nlo)
    radf=np.zeros(nlo)
    radfp=np.zeros(nlo)
    xf=np.zeros(nlo)
    yf=np.zeros(nlo)
    xfp=np.zeros(nlo)
    yfp=np.zeros(nlo)

    for i in range(0,nlo):
        lonf[i]=(i+0.5)*360/nlo 
        dlx=np.mod(lar-lonf[i]+720+180,360)-180
        foo=(np.abs(dlx) < dl/2) & np.isfinite(imx) & (np.abs(rar-42.5e3)<2e3) & (imx<1e3)
        if len(imx[foo])>10:
            imxx=imx[foo]
            rax=rar[foo]
            foo=np.argsort(rax)
            ray=rax[foo]
            imy=imxx[foo]
            imy=imy-np.nanmin(imy)
            foox=imy>0.1*np.nanmax(imy)
            raz=ray[foox]
            imz=imy[foox]
            initial_guess=[np.max(imz),42e3,500,0,0]
            try:
                popt, pcov = opt.curve_fit(gauss2, raz,imz, p0=initial_guess,
                                      bounds=((0,40.5e3,2,-100,-1),(np.inf,44.5e3,2e3,100,1)))  
            except:
                popt=np.zeros(4)
            radf[i]=popt[1]
            radfp[i]=rad5pred(lonf[i]+180,jd) #180 degrees added arbitrarily to fit.
            xfp[i]=interpx(radfp[i],lonf[i])
            yfp[i]=interpy(radfp[i],lonf[i])
            xf[i]=interpx(radf[i],lonf[i])
            yf[i]=interpy(radf[i],lonf[i])
        #plt.plot(raz,imz)
        #print(popt)
        #plt.show()

        
        
    if disp != None:     
        plt.figure(figsize=[20,20])
        plt.imshow(imx, vmin=0, vmax=vmax, cmap='gray')
        plt.contour(rar, colors='green', linestyles='dashed',
                    levels=[42234,44718,45661,47627,48300,51149.])
        plt.plot(xf,yf, 'co')
        plt.plot(xfp,yfp, 'go')
        plt.xlim([xcen-imwidth,xcen+imwidth])
        plt.ylim([ycen+imwidth,ycen-imwidth])
        plt.show()
        plt.plot(lonf,radf)
        plt.plot(lonf,radfp)
        plt.show()
    foo=(np.abs(radf-42.5e3)<2e3)
    xshift=xoff-2*(np.nanmean(xfp[foo])-np.nanmean(xf[foo])) #Factor of 2 based on inspection with data.
    yshift=yoff-2*(np.nanmean(yfp[foo])-np.nanmean(yf[foo]))
    return(xshift,yshift)


# In[4]:


def Uranus_jwstnav_align_ring2(image_file, xoff, yoff,disp=None, vmax=None, imwidth=None, 
                   reproj=None, savefile=None, saveimg=None, twist=None, filter=None, vmax2=None):

    #Read image_file and get relevant parameters from header
    hdul=fits.open(image_file)
    hdr=hdul[1].header
    ima=fits.getdata(image_file, ext=1).astype(float)
    ni=len(ima[:,0,0])
    npix1=len(ima[0,:,0])
    npix2=len(ima[0,:,0])
    
    imx=np.nanmedian(ima,axis=0) 
    imb=np.zeros([ni,npix1,npix2])
    for i in range(ni):
        imb[i,:,:]=ima[i,:,:]-np.nanmedian(ima,axis=0)

    
    tstart=(hdr['MJD-BEG'])
    tend=(hdr['MJD-END'])        
    etime=(hdr['MJD-AVG'])
    jd = etime + 2400000.5
    jdstart = tstart + 2400000.5
    jdend = tend + 2400000.5
    t = Time(jdstart, format='jd')
    jdstart_tdb=t.tdb.jd
    t = Time(jdend, format='jd')
    jdend_tdb=t.tdb.jd
    t = Time(jd, format='jd')
    utc = t.to_datetime()
    jd_tdb=t.tdb.jd

    times=np.zeros(ni)
    for j in range(ni):
        times[j]=jdstart_tdb+(j+.5)*(jdend_tdb-jdstart_tdb)/(ni)
 
    #print(utc)
    #tepoch=Time('1986-01-16T12:00:00',format='isot')
    #jdref=tepoch.jd
    #print(jd,jdref)
    f = fits.open(image_file)
    w = WCS(f[1], naxis=2)
    naxis1=hdr['NAXIS1']
    naxis2=hdr['NAXIS2']
    x = np.arange(naxis1)-xoff
    y = np.arange(naxis2)-yoff
    X, Y = np.meshgrid(x,y)
    ras1, decs1 = w.wcs_pix2world(X, Y, 0)
    model = datamodels.open(image_file)
    detector_to_world = model.meta.wcs.get_transform('detector', 'world')
    ras1, decs1 = detector_to_world(X, Y)

        #generate arrays of pixel indices
    xxar=np.zeros([npix2,npix1])
    yyar=np.zeros([npix2,npix1])
    for i in range(npix1):
        xxar[:,i]=1.0*i
        yyar[:,i]=np.linspace(0,npix2-1,npix2)
        
    #Compute pixel coordinates of uranus, its pole and the moons    
    upole={'lon': 0.00 * u.deg, 'lat': 90.0 * u.deg, 'elevation': 0 * u.km, 'body': 799}
                  

    #Compute radius and longitude of each pixel in the ringplane
    obj = Horizons(id=799, location='500@-170', epochs=jd_tdb)  
    vecs=obj.vectors()
    eph=obj.ephemerides(extra_precision=True)
    raref=eph['RA']
    raref=raref[0]
    decref=eph['DEC']
    decref=decref[0]
    uradist=vecs['range']  
    #print(raref,decref)
    obj2 = Horizons(id=upole, location='500@-170', epochs=jd_tdb)
    vecs2=obj2.vectors()
    eph2=obj2.ephemerides(extra_precision=True)
    raref2=eph2['RA']
    raref2=raref2[0]
    decref2=eph2['DEC']
    decref2=decref2[0]
    #print(raref2,decref2)
    pos1=[vecs['x'],vecs['y'],vecs['z']]
    pos2=[vecs2['x'],vecs2['y'],vecs2['z']]
    pos1=np.array(pos1)
    pos2=np.array(pos2)
    pos1=pos1[:,0]
    pos2=pos2[:,0]
    rho1=pos1/np.sqrt(pos1[0]**2+pos1[1]**2+pos1[2]**2)
    rho2=pos2/np.sqrt(pos2[0]**2+pos2[1]**2+pos2[2]**2)
    dpos=pos2-pos1
    rhod=dpos/np.sqrt(dpos[0]**2+dpos[1]**2+dpos[2]**2)
    rhox=np.zeros(3)
    rhox[0]=1/np.sqrt(1+rhod[0]**2/rhod[1]**2)
    rhox[1]=-rhod[0]/rhod[1]/np.sqrt(1+rhod[0]**2/rhod[1]**2)
    rhoy=np.zeros(3)
    rhoy[0]=(rho1[1]*rhod[2]-rho1[2]*rhod[1])
    rhoy[1]=(rho1[2]*rhod[0]-rho1[0]*rhod[2])
    rhoy[2]=(rho1[0]*rhod[1]-rho1[1]*rhod[0])
    rhoz=rhoy/np.sqrt(rhoy[0]**2+rhoy[1]**2+rhoy[2]**2)
    lobs=np.arccos(rhox[0]*rhoz[0]+rhox[1]*rhoz[1])*180/np.pi+270
    #Rough estimate of inertial longitude of observer, seems off a few degrees from PDS 113024
    Bobs=90-np.arccos(np.abs(rho1[0]*rhod[0]+rho1[1]*rhod[1]+rho1[2]*rhod[2]))*180/np.pi
    Bobs=np.array(Bobs)
    print(utc, Bobs,lobs)
    print(raref,decref,raref2,decref2)
    #Bobs=np.arctan(np.tan(24973/25559*eph['PDObsLat']*np.pi/180))*180/np.pi
    #Bsun=np.arctan(np.tan(24973/25559*eph['PDSunLat']*np.pi/180))*180/np.pi
    #lobs=360-eph['PDObsLon']
    #lsun=360-eph['PDObsLon']
    dras=(ras1-raref)*np.cos(decs1*np.pi/180)*np.pi/180
    ddecs=(decs1-decref)*np.pi/180
    drap=(raref2-raref)*np.cos(decref2*np.pi/180)*np.pi/180
    ddecp=(decref2-decref)*np.pi/180
    rotang=np.arctan2(drap,ddecp)*180/np.pi
    print(rotang)
    drax=(dras)*np.cos(rotang*np.pi/180)-(ddecs)*np.sin(rotang*np.pi/180)
    ddecx=(dras)*np.sin(rotang*np.pi/180)+(ddecs)*np.cos(rotang*np.pi/180)
    lar=-np.arctan2(drax,ddecx/np.sin(Bobs*np.pi/180))*180/np.pi
    rar=np.sqrt((drax)**2+((ddecx)/np.sin(Bobs*np.pi/180))**2)*uradist*1.496e8
    lar=np.mod(lar+lobs+720,360)
    foor=(rar<100e3)
    interpx = CloughTocher2DInterpolator(list(zip(rar[foor], lar[foor])), xxar[foor])
    interpy = CloughTocher2DInterpolator(list(zip(rar[foor], lar[foor])), yyar[foor])
    xcen=np.mean(xxar[(rar==np.nanmin(rar))])
    ycen=np.mean(yyar[(rar==np.nanmin(rar))])
    

    GMu=5793950.61
    rref=100e3
    nref=np.sqrt(GMu/rref**3)*180/np.pi
    dtimes=(times-jd_tdb)*24*3600
    dlons=nref*dtimes
    print(dlons)
    imc=np.zeros([ni,npix1,npix2])
    xar=np.array(rar*np.cos(lar*np.pi/180))
    yar=np.array(rar*np.sin(lar*np.pi/180))
    x0=xcen
    y0=ycen
    pixr=int(300)
    foor=(rar<200e3)
    for i in range(ni):
        print(i)
        angfact=(100e3/rar)**(3./2.)*dlons[i]
        slar=np.mod(np.mod((lar-angfact),360)+720,360)
        xsr=np.array(rar*np.cos(slar*np.pi/180))
        ysr=np.array(rar*np.sin(slar*np.pi/180))
        imx=imb[i,:,:]
        interp = LinearNDInterpolator(list(zip(xsr[foor],ysr[foor])), imx[foor])
#interp = CloughTocher2DInterpolator(list(zip(np.reshape(xsr[700:1300,700:1300],600*600), 
#                                       np.reshape(ysr[700:1300,700:1300],600*600))), 
#                                                    np.reshape(imx[700:1300,700:1300],600*600))
        xx=interp(xar,yar)
        imc[i,:,:]=xx

    obs=[799,upole,701,702,703,704,705,706,707,708,709,710,711,712,713,714,715,725,726,727]
    labs=['Uranus','Pole','Ariel','Umbriel','Titania','Oberon','Miranda',
          'Cordelia','Ophelia','Bianca','Cressida','Desdemona','Juliet','Portia','Rosalind',
          'Belinda','Puck','Perdita','Mab','Cupid']
    nobs=len(obs)
    rams=np.zeros(nobs)
    decms=np.zeros(nobs)
    xls=np.zeros(nobs)
    yls=np.zeros(nobs)
    for i in range(nobs):
            obj = Horizons(id=obs[i], location='500@-170', epochs=jd_tdb)
            eph=obj.ephemerides(extra_precision=True)
            ra=eph['RA']
            dec=eph['DEC']
            rams[i]=(ra[0])
            decms[i]=(dec[0]) 
            dist=np.sqrt((ras1-rams[i])**2*np.cos(decms[i]*np.pi/180)**2+(decs1-decms[i])**2)
            foo=(dist==np.nanmin(dist))
            xls[i]=(np.mean(xxar[foo]))
            yls[i]=(np.mean(yyar[foo]))

    print(xcen,xls[0:1],ycen, yls[0])

    
    if imwidth == None:
        imwidth=200
    if vmax == None:
        vmax=50
    if disp != None:    
       # for k in range(ni):
       #         plt.figure(figsize=[20,20])
       #         plt.imshow(imc[k,:,:], vmin=-vmax, vmax=vmax, cmap='gray')
       #         plt.plot(np.array(xls), np.array(yls), 'co', mfc='none')
       #         for i in range(nobs):
       #             plt.annotate(r'   '+labs[i],[xls[i],yls[i]], color='cyan')
       #         #print(labs[i],[yls[k,i],xls[k,i]])
       #         plt.contour(rar, colors='green', linestyles='dashed',
       #             levels=[42234,44718,45661,47627,48300,51149.])
       #         plt.xlim([xcen-imwidth,xcen+imwidth])
       #         plt.ylim([ycen-imwidth,ycen+imwidth])
       #         plt.show()
       #         plt.figure(figsize=[20,5])
                #plt.plot(rar/1e3, ima[k,:,:], 'k.')
                #plt.xlim([40,55])
                #plt.xlabel('Radius (1000 km)')
                #plt.ylabel('Brightness (MJy/Sr)')
                #plt.ylim([0,vmax*100])
                #plt.show()
        plt.figure(figsize=[20,20])
        plt.imshow(np.nanmean(imc, axis=0), vmin=-vmax, vmax=vmax, cmap='gray')  
        plt.plot(np.array(xls), np.array(yls), 'co', mfc='none')
        for i in range(nobs):
                    plt.annotate(r'   '+labs[i],[xls[i],yls[i]], color='cyan')
        plt.contour(rar, colors='green', linestyles='dashed',
                    levels=[42234,44718,45661,47627,48300,51149.])
        plt.xlim([xcen-imwidth,xcen+imwidth])
        plt.ylim([ycen-imwidth,ycen+imwidth])
        plt.show()
            
    if saveimg != None:
            filenamey=image_file[:-5]+'_alignringr.fits'
            hdu = fits.PrimaryHDU(data=np.array(rar))
            hdu.writeto(filenamey, overwrite=True)
            print('written image')
            filenamey=image_file[:-5]+'_alignringl.fits'
            hdu = fits.PrimaryHDU(data=np.array(lar))
            hdu.writeto(filenamey, overwrite=True)
            print('written image')
            filenamey=image_file[:-5]+'_alignringim.fits'
            hdu = fits.PrimaryHDU(data=imc)
            hdu.writeto(filenamey, overwrite=True)
            print('written image')
            filenamey=image_file[:-5]+'_alignringra.fits'
            hdu = fits.PrimaryHDU(data=ras1)
            hdu.writeto(filenamey, overwrite=True)
            print('written image')
            filenamey=image_file[:-5]+'_alignringdec.fits'
            hdu = fits.PrimaryHDU(data=decs1)
            hdu.writeto(filenamey, overwrite=True)
            print('written image')
    return times,imb,imc,rar, lar
  


# In[5]:


file='jw06379001001_02101_00001_nrcb1_calints.fits'
xoff=0
yoff=-0
xoff,yoff = Uranus_jwstnav_align_ring(file,xoff,yoff, imwidth=150, vmax=50, disp=1)
print(xoff,yoff)


# In[6]:


def ringalignproc(file, xoff,yoff,imwidth=None, vmax=None,saveimg=None):
    xoff,yoff = Uranus_jwstnav_align_ring(file,xoff,yoff)
    print(xoff,yoff)
    #xoff,yoff = Uranus_jwstnav_align_ring(file,xoff,yoff)
    #print(xoff,yoff)
    xoff,yoff = Uranus_jwstnav_align_ring5(file,xoff,yoff)
    print(xoff,yoff)
    xoff,yoff = Uranus_jwstnav_align_ring5(file,xoff,yoff, imwidth=150, vmax=50, disp=1)
    print(xoff,yoff)
    times,imb,imc,rar, lar = Uranus_jwstnav_align_ring2(file, xoff,yoff, disp=1, imwidth=imwidth, vmax=vmax, saveimg=saveimg)


# In[7]:


file='jw06379001001_02101_00001_nrcb1_calints.fits'
xoff=0
yoff=0
ringalignproc(file, xoff,yoff,imwidth=200, vmax=1)


# In[8]:


files=['jw06379001001_02101_00001_nrcb1_calints.fits',
        'jw06379001001_02101_00002_nrcb1_calints.fits',
        'jw06379001001_02101_00003_nrcb1_calints.fits',
        'jw06379001001_02101_00004_nrcb1_calints.fits',
        'jw06379001001_02101_00005_nrcb1_calints.fits',
        'jw06379001001_02103_00001_nrcb1_calints.fits',
        'jw06379001001_02103_00002_nrcb1_calints.fits',
        'jw06379001001_02103_00003_nrcb1_calints.fits',
        'jw06379001001_02103_00004_nrcb1_calints.fits',
        'jw06379001001_02103_00005_nrcb1_calints.fits']
for i in range(10):
    xoff=0
    yoff=0
    ringalignproc(files[i], xoff,yoff,imwidth=200, vmax=1,saveimg=1)


# In[9]:


files=['jw09482001001_02101_00001_nrcb1_calints.fits',
        'jw09482001001_02101_00002_nrcb1_calints.fits',
        'jw09482001001_02101_00003_nrcb1_calints.fits',
        'jw09482001001_02101_00004_nrcb1_calints.fits',
        'jw09482001001_02101_00005_nrcb1_calints.fits',
        'jw09482001001_02101_00006_nrcb1_calints.fits']
for i in range(6):
    xoff=0
    yoff=0
    ringalignproc(files[i], xoff,yoff,imwidth=200, vmax=1,saveimg=1)

