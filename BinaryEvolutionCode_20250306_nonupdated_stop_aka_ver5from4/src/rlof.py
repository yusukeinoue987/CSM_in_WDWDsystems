import numpy as np
import os as os#Inoue 追加変更
from astropy.table import Table
from scipy.integrate import solve_ivp
from Constants import Constants


class RLOF:
    """
    CLASS RLOF:
    Initialize a binary system with set properties, then integrate its evolution during Roche lobe overflow.
    
    Example:
    
    >>> r = RLOF(Md0=2.e33,
         Ma0=1.e33,
         Rd0=7e12,
         Ra0=0.0,
         Ggrav=6.674e-8,
         a0_mode='Roche_limit_fraction',
         f_roche_limit=0.9,
         gamma_adiabatic=5./3.,
         gamma_structure=5./3.,
         fcorot0=1.0)

    >>> r.integrate(2e7,Ntimes=1001)
    
    """
    def __init__(self,
                 Md0=2.e33,
                 Ma0=1.e33,
                 Rd0=7e10,
                 Ra0=7e8,
                 Ggrav=6.674e-8,
                 a0_mode = 'Roche_limit_fraction',
                 a0 = 1.e11,
                 P0=86400.0,
                 f_roche_limit=0.99,
                 Rdfunc=None,
                 fcorot0=1.0,
                 gamma_adiabatic=5./3.,
                 gamma_structure=5./3.,
                 amin_integrate=None,
                 Mdtot=None,
                 verbose=True):
        
        """
        Parameters:
        
        Md0=2.e33,              # initial donor mass
        
        Ma0=1.e33,              # initial accretor mass
        
        Rd0=7e10,               # initial donor radius
        
        Ra0=0.0,                # initial accretor radius (must be >0 if acc_mode='eddington' in integrate)
        
        Ggrav=6.674e-8,         # gravitational constant (sets unit system)
        
        a0_mode = 'Roche_limit_fraction',   # how to initialize the separation, options: manual, Roche_limit_fraction, period
        
        a0 = 1.e11,             # initial separation, if set with a0_mode='manual'
        
        P0 = 86400.0            # initial target orbital period, if a0_mode='period'
        
        f_roche_limit=0.99,     # initial fraction of Roche limit separation given other params, if a0_mode=Roche_limit_fraction
        
        Rdfunc=None,            # donor-star radius function:  Rd/Rd0 = Rdfunc(Md/Md0) 
        
        fcorot0=1.0,            # initial degree of synchronization, range 0-1. 
        
        gamma_adiabatic=5./3.,  # equation of state of donor, gamma_adiabatic , along an adiabat: P \propto \rho^gamma_adiabatic
        
        gamma_structure=5./3.   # structural gamma of the donor star (polytropic gamma): gamma_structure=1+1/n
        
        fcorot0=1.0,             # initial degree of binary corotation
        
        gamma_adiabatic=5./3.,   # gas equation of state: adiabatic index
        
        gamma_structure=5./3.    # polytropic index of the donor gamma_structure = 1 + 1/n
        
        Mdtot = None,            # original total mass of the donor (if Md0 is intended to be less than the original donor mass, as in starting part way through the donor mass radius relationship. 

        verbose = True           # print information? 
        """
        
        self.c = Constants()
        self.t0 = 0.0
        self.Md0 = Md0
        self.Ma0 = Ma0
        self.Rd0 = Rd0
        self.Ra0 = Ra0
        self.G  = Ggrav
        self.Mtot0 = self.Md0 + self.Ma0
        #=========-Inoue追加変更(始まり)=============
        self.h  = 6.6260755e-27
        self.mp = 1.6726219e-24
        self.me = 9.10938356e-28
        self.c  = 2.99792458e10
        self.time_count = 0
        self.kappa=0.2
        #=========-Inoue追加変更(終わり)=============
        
        if a0_mode == 'manual':
            self.a0  = a0
        elif a0_mode == 'Roche_limit_fraction':
            self.a0 = f_roche_limit * (self.a_o_RL(self.Md0/self.Ma0))**-1 * self.Rd0
        elif a0_mode == 'period':
            self.a0 = (self.G*self.Mtot0 *(P0/(2*np.pi))**2 )**(1./3.)
            
        if (self.a0<Rd0+Ra0):
            print("IC error")
            os._exit(os.EX_OK)
            
        if Rdfunc==None:#不要
            self.Rdfunc = self.Rdfunc_constant
        else:
            self.Rdfunc = Rdfunc
        
        self.fcorot = fcorot0
        self.gamma_adiabatic = gamma_adiabatic
        self.gamma_structure = gamma_structure


        if amin_integrate == None:
            self.amin = self.Rd0 + self.Ra0
        else:
            self.amin = amin_integrate#donor radius
            

        if Mdtot == None:#不要
            self.Mdtot = Md0
        else:
            self.Mdtot = Mdtot

        if(verbose==True):
            print("=== RLOF: binary defined =======")
            print("Md0 = ",self.Md0)
            print("Ma0 = ",self.Ma0)
            print("Rd0 = ",self.Rd0)
            print("Ra0 = ",self.Ra0)
            print("a0 = ",self.a0)
            print("a0/(Ra0+Rd0) = ",self.a0/(self.Ra0+self.Rd0))
            print("G = ",self.G)
            print("----------donor star------------")
            print("Md0 = ",self.Md0)
            print("Md(original) = ",self.Mdtot)
            print("Rd0 = ",self.Rd0)
            print("Rdfunc = ",self.Rdfunc)
            print("fcorot0 = ",self.fcorot)
            print("gamma_adiabatic = ",self.gamma_adiabatic)
            print("gamma_structure = ",self.gamma_structure)
            print("================================")
        
            
    def Rdfunc_constant(self,Mdonor_over_Mdtot):#不要
        """ 
        default version of donor radius (R/R0) as a function of donor mass (M/M0)
            R/R0 = f(M/M0)
        """
        Rd_over_Rd0 = 1.0
        return Rd_over_Rd0
        
        
    def a_o_RL(self,q):
        """Eggelton formula, q=Md/Ma
        this is: RL/a where a is separation and RL is the Roche Lobe radius (around the donor)"""
        return (0.49*q**(2./3.)/(0.6*q**(2./3.) + np.log(1+q**(1./3.))))

        
    def p_orb(self,Mtot,a):
        """Orbital period"""
        return (2*np.pi*np.sqrt(a**3/(self.G*Mtot)))
    
    
    def mdot_donor(self,a,md,ma,rd):#Webbink 1984, Kremer+ 15
#         ここにaccretorの時間変化も作ろうか・
        rL = self.a_o_RL(md/ma)*a#Roche robe radius
        #=========Inoue追加変更(始まり)===================
        q=md/ma
        mu=md/(ma+md)
        x_l1 = (0.696*q**(1/3)-0.189*q**(2/3))/(1+0.014*q)#L1からdonor starの中心までの距離(in units of a); eq. (15) from Han&Webbink 1999
        a_2_marsh = mu/x_l1**3 + (1-mu)/(1-x_l1)**3#Webbinl 1977 or Marsh 04
        func_massloss = 8.0*(np.pi**3)/9.0\
                        *(5*self.G*self.me/self.h/self.h)**(3/2)\
                        *(2*self.mp)**(5/2)\
                        /self.p_orb(md+ma,a)\
                        *(3*mu*md/(5* self.a_o_RL(md/ma) *rd))**(3/2)\
                        *(a_2_marsh*(a_2_marsh-1))**(-1/2)
        mdot_d = -func_massloss*(rd-rL)**3
        if (rd-rL<0):#RLOFしない
            print("mdot_d>0; rd-rL<0 error",rd/rL)
            mdot_d = 0.0
        #=========Inoue追加変更(終わり)===================
        if mdot_d<=0:
            return mdot_d
        else:
            print("mdot_d>0 error",rd/rL)
            os._exit(os.EX_OK)

            
    def eddington_accretion_mass(self,ma,md,ra,a):#Han&Webbink 1999
        # ここにMdoteddのcodeを書いてsolT[Medd]の配列に入れて出力する。
        g_a=self.G*ma/(ra**2)-2/3*ra*self.G*(ma+md)/(a**3)#accretorの平均重力加速度; Han&Webbink 1999, Marsh+ 2004
        Leddington = 4*np.pi*(ra**2)*self.c*g_a/self.kappa#Han&Webbink 1999のL_edd
        q=md/ma
        x_l1 = (0.696*q**(1/3)-0.189*q**(2/3))/(1+0.014*q)#L1からdonor starの中心までの距離(in units of a); eq. (15) from Han&Webbink 1999
        "ここらへんのポテンシャル、lowest orderとかからとってきたりしてるから自分で導出して正確なやつにした方がいいかも"
        phi_l1=-self.G*md/(x_l1*a)\
                -self.G*ma/(a-x_l1*a)\
                -self.G*(ma+md)/(2*a**3)*(x_l1*a-1/(1+q)*a)**2
        phi_a=-self.G*md/a\
                -self.G*ma/ra\
                -self.G*(ma+md)/(2*a**3)*(2/3*ra**2+(a-1/(1+q)*a)**2)
        output_dMedddt=Leddington/(phi_l1-phi_a)#>0
        return output_dMedddt

    
    def derivs(self,t,vec,
           loss_mode="simulation",
           mdot_mode='simulation',
           acc_mode="manual",
           beta_manual=0.0,
           alpha_manual=1.0,
           vwind=4.0e8,
           l_wind=0.6):#多分ここに微分方程式が集まっている

        """Pols Ch 7, Lajoie&Sills 2011
        vector:
        md = mass of donor
        ma = mass of accretor
        a = separation
        mloss = mass loss total#Inoue追加変更
        params:
        t = time

        loss_mode = donor, accretor, l2 -- specific angular momentum of material lost
        acc_modt = "Eddington, manual" -- eddington assumes cgs units
        """

        # unpack    
        md,ma,a,mloss,rd,ra = vec#Inoue追加変更
        m_solar=1.99e33
        r_solar=6.96*10**10
        m_ch=1.44*m_solar
        m_p=0.00057*m_solar
        rd = 0.0114*((md/m_ch)**(-2/3)-(md/m_ch)**(2/3))**0.5\
                *(1+3.5*(md/m_p)**(-2/3)+(md/m_p)**(-1))**(-2/3)*r_solar
  
        # set mdot
        dmddt = self.mdot_donor(a,md,ma,rd)#<=0

        # accretion fraction
        if acc_mode=='massloss_fraction':#Inoue追加変更
            g_a=self.G*ma/(ra**2)-2/3*ra*self.G*(ma+md)/(a**3)#accretorの平均重力加速度?tidal(とは?)も考慮しているらしいが。Han&Webbink 1999, Marsh+ 2004
            Leddington = 4*np.pi*(ra**2)*self.c*g_a/0.2#Han&Webbink 1999のL_edd
            x_l1 = (0.696*(md/ma)**(1/3)-0.189*(md/ma)**(2/3))/(1+0.014*(md/ma))*a#L1からdonor starの中心までの距離≒eq. (15)*a in Han&Webbink 1999
            phi_l1=-self.G*md/x_l1\
                    -self.G*ma/(a-x_l1)\
                    -self.G*(ma+md)/(2*a**3)*(x_l1-ma/(ma+md)*a)**2#Han&Webbink 1999
            phi_a=-self.G*md/a\
                    -self.G*ma/ra\
                    -self.G*(ma+md)/(2*a**3)*((a-ma/(ma+md)*a)**2+2/3*ra**2)#Han&Webbink 1999;#これa-raじゃなくて内側外側の平均とってa
            dmdt_edd = Leddington/(phi_l1-phi_a)#>0
#             "このif文のなかまだデバッグしてない"
#             if (dmdt_edd<abs(dmddt)):#SuperEddington
#                 dmlossdt = -(abs(dmddt)-dmdt_edd)#<0
#                 dmadt = dmdt_edd#>0
#             else:#質量が飛ばない
#                 dmlossdt = 0.0
#                 dmadt = -dmddt#>0
            "これ採用"
            L_acc_deposition=abs(dmddt)*(phi_l1-phi_a)#Accretion flowによるEnergy deposition
            f_loss=(phi_l1-phi_a)/(-phi_a+0.5*vwind**2)
            if (dmdt_edd<abs(dmddt)):#SuperEddington
#                 dmlossdt = -ra*L_acc_deposition/(self.G*(ma+md))#<0
                dmlossdt = -f_loss*abs(dmddt)#<0
                dmadt = abs(dmddt)-abs(dmlossdt)#>0
            else:#質量が飛ばない
                dmlossdt = 0.0
                dmadt = -dmddt#>0
        else:
            print( "INVALID acc_mode")

        
        # orbital evolution
        q=md/ma
        rh_acc = 0.04948-0.03815*np.log10(q)+0.04752*np.log10(q)**2-0.006973*np.log10(q)**3#Lubow&Shu 1975,Neleman+ 01
        "こういうrh_accをsimulationでfitting式導出するみたいな研究もやりたいな、WDのmdotのfitting式を算出するとか"
        #         rh_acc = 0.0883+0.04858*np.log10(q**-1)+0.11489*(np.log10(q**-1))**2-0.020475*(np.log10(q**-1))**3#Verbunt&Rappaport 1988から採用; Lubow&Shu 1975よりも適用範囲が大きいかも?
        if (rh_acc*a>ra):#disk formationの判定
            rh_acc=ra/a#Chap2.4 in Marsh +04; Accretor表面から降着s
#             print("disk formation")
#             os._exit(os.EX_OK)
        
        "windのspecific angular momentumの見積もりが一番大事、どうすればいいか検討ついてないがHachisu+ 08(これは読んで参考文献たくさん発見した、Hachisu&Kato&Nomoto 1999(6?)のfitting式、windのvelocityが大事ぽい、Kato&Hachisu 94読むと割と加速には時間かかってそうだからlow velocityということでいいのでは、Eliot+ 16の論文も読む),Macleod&loeb 20a, b, Pejcha+ 16を読んでみて、fit式の論文とかに取り組む"
#         gamma_loss=(1.2**2)*((ma+md)**2)/(md*ma)#L2から脱出
#         gamma_loss = md/ma #=q; Accretorの位置から高速で脱出   
#         gamma_loss = 1/q+1/2 #縮小と拡大の境界
        
        
        djgwdtoverjorb = -32/5*(self.G*self.G*self.G)/(self.c*self.c*self.c*self.c*self.c)*(ma*md*(ma+md)/a**4) #"Landau&Lifshitz 1975, Marsh+ 04"
        djmtdtoverjorb = ((1+q)*rh_acc)**0.5*dmddt/md #"Verbunt&Rappaport 1988, Marsh+ 04"
#         djwinddtoverjorb = gamma_loss*dmlossdt/(md+ma) #"Hachisu,Kato&Nomoto 08, Macleod&loeb 2020a"
#         v_orb=(self.G*(ma+md)/a)**0.5#軌道速度
#         print(self.G,ma/(2*10**3),md/(2*10**3),a/10**9,v_orb/(10**8))


#         l_wind=max(1.7-0.55*(v_csm/v_orb)**2,(q/(1+q))**2)
#         l_wind=(q/(1+q))**2
        djwinddtoverjorb = l_wind*dmlossdt*(md+ma)/(md*ma) #"Hachisu,Kato&Nomoto 08, Macleod&loeb 2020a"
        if (djgwdtoverjorb>0) or (djmtdtoverjorb>0) or (djwinddtoverjorb>0):
            os._exit(os.EX_OK)
                                             
        dadt = a*(dmadt+dmddt)/(ma+md) - 2*a*dmadt/ma - 2*a*dmddt/md \
                + 2*a*djgwdtoverjorb\
                + 2*a*djmtdtoverjorb\
                + 2*a*djwinddtoverjorb
        
#         dadt = 0.0 \
#                 + 2*a*djwinddtoverjorb\
#                 + 2*a*djmtdtoverjorb\
#                 + 2*a*djgwdtoverjorb\

#         dadt = dadt

        
#         ここにDonor半径の変化の式を入れる
#         drddt=-1/3*dmddt/md*rd#Inoue追加変更20240918Donorの半径変化;Marsh+ 04, Gokahle+ 07
#         dradt=-1/3*dmadt/ma*ra#Inoue追加変更20240918Donorの半径変化;Marsh+ 04, Gokahle+ 07
        "多分馴染むことはない。Han&Webbinkはthermal lagを考慮していないので、Gokhale +07で勉強が必要;ここの定式化が一番大事かも"

        drddt=0.0
        dradt=0.0

        
        if (t>self.time_count*3.1556925*10**7):
            print("time [year]",t/(3.1556925*10**7),"time_count",self.time_count)
            self.time_count=self.time_count+1
        
        return np.array( (dmddt,dmadt,dadt,dmlossdt,drddt,dradt) )
    
    def __event_CE(self,t,vec):#質量輸送計算の終了条件
        md,ma,a,mloss,rd,ra = vec
        m_solar=1.99e33
        r_solar=6.96*10**10
        m_ch=1.44*m_solar
        m_p=0.00057*m_solar
        rd = 0.0114*((md/m_ch)**(-2/3)-(md/m_ch)**(2/3))**0.5\
                *(1+3.5*(md/m_p)**(-2/3)+(md/m_p)**(-1))**(-2/3)*r_solar
        
        a_end=max(2*(ma/md)**(1/3)*rd, rd+ra)#Uno&Maeda 2020bなど
#         a_end=self.amin
        return a_end -a
    __event_CE.terminal = True
    
    
#     def __event_CE(self,t,vec):#質量輸送計算の終了条件
#         md,ma,a,mloss,rd,ra = vec
#         m_solar=1.99e33
#         r_solar=6.96*10**10
#         m_ch=1.44*m_solar
#         m_p=0.00057*m_solar
#         rd = 0.0114*((md/m_ch)**(-2/3)-(md/m_ch)**(2/3))**0.5\
#                 *(1+3.5*(md/m_p)**(-2/3)+(md/m_p)**(-1))**(-2/3)*r_solar
  
#         # set mdot
#         dmddt = self.mdot_donor(a,md,ma,rd)#<=0
            
#         return abs(dmddt)-10000.0*m_solar/(3.154e7)
#     __event_CE.terminal = True
    "これtidal半径にしたい?それかVMが発生するcriterionを満たす質量降着率とか"
    
    def integrate(self,dt,
                  Ntimes=101,
                  loss_mode="simulation",
                  mdot_mode='simulation',
                  acc_mode="manual",
                  beta_manual=0.0,
                  alpha_manual=1.0,
                  rtol=1.e-8,
                  vwind=4.0e8,
                  l_wind=0.6,
                  return_ivp=False,
                  verbose=True):
        """ 
        Integrate the solution forward from the initial conditions to time = dt, saving Ntimes outputs. 
        Returns an astropy Table.
        
        Parameters:
        dt,                      # time to integrate to 
        Ntimes=101,              # number of outputs to save
        loss_mode="simulation",  # specific angular momentum loss mode, options: donor, accretor, l2, simulation
        mdot_mode='simulation',  # normalization of mdot_donor, options: manual, simulation
        acc_mode="manual",       # mode of accretion by the accretor, options: manual, eddington
        beta_manual=0.0,         # if acc_mode='manual', this is the fraction accreted by the accretor
        alpha_manual=1.0,        # if mdot_mode='manual', this is the normalization factor alpha
        return_ivp=False,        # return the full ivp output from solve_ivp
        verbose = True           # print diagnostic output
        """
        
        ic = (self.Md0,self.Ma0,self.a0,1.0,self.Rd0,self.Ra0)#Inoue追加変更;初期条件(Donor mass, Accretor mass, orbital separation, mass loss total);mass loss total=0.0だったらerror出るので>0でやる。1.0 gだから全然問題ないでしょう。
        times = np.linspace(self.t0,self.t0+dt,Ntimes)#時間の出力の方法
#         #-------------------------Inoue追加変更(始まり)---------------------------------------
#         def custom_time_intervals(t0, t_end, Ntimes):
#         times = []
#         for i in range(Ntimes):
#             t=t0
#             if (t<t_end):
#                 t=t+1/time
#             time = t0 + k_coef/np.log10(time)#dt * (np.log1p(i - Ntimes/2) / np.log1p(Ntimes/2))
#             times.append(time)
#         return np.array(times)

#         # 分割を実行
#         times = custom_time_intervals(self.t0,self.t0+dt, Ntimes)
#         #-------------------------Inoue追加変更(終わり)---------------------------------------
# https://www.physics.okayama-u.ac.jp/~otsuki/lecture/CompPhys2/ode/ode.html
#         https://docs.scipy.org/doc/scipy/reference/integrate.html
        #method='BDF';Implicit method based on backward-differentiation formulas.
        #method='LSODA';Adams/BDF method with automatic stiffness detection and switching.
        #method='Radau';Implicit Runge-Kutta method of Radau IIA family of order 5.
        #method='RK45';Explicit Runge-Kutta method of order 5(4).
        #method='DOP853';Explicit Runge-Kutta method of order 8.
        ivp = solve_ivp(fun=lambda t, y: self.derivs(t, y,loss_mode,mdot_mode,acc_mode,beta_manual,alpha_manual,vwind,l_wind),
                        t_span=(times[0],times[-1]),
                        y0=np.array(ic),
                        t_eval=times,
                        events=(self.__event_CE),
#                         method='BDF',
#                         method='LSODA',
#                         method='Radau',
                        method='RK45',
#                         method='DOP853',
                        rtol=rtol,
                        atol=0.0)

        if (verbose==True):
            print ("---- integration ---------------")
            print ("solver message: ",ivp.message)
            print ("events: ",ivp.t_events)
            print("self.amin: ",self.amin)#inoue変更追加20240830
            print("self.Ra0: ",self.Ra0)
#             print("a: ",a)#inoue変更追加20240830
#             print("self.amin-a: ",self.amin-a)#inoue変更追加20240830
            print ("--------------------------------")
        
        solT = Table(data=ivp.y.T,names=['Md','Ma','a',"Mloss","Rd","Ra"])
        solT['t'] = ivp.t
#         solT['Rd'] = self.Rdfunc(solT['Md']/self.Mdtot) * self.Rd0
#         solT['Ra'] = self.Ra0
        solT['dMedddt']=self.eddington_accretion_mass(solT['Ma'],solT['Md'],solT['Ra'],solT['a'])
        solT['dMddt']=np.gradient(solT['Md'])/np.gradient(solT['t'])
        solT['dMadt']=np.gradient(solT['Ma'])/np.gradient(solT['t'])#Inoue追加変更
        solT['dMlossdt']=np.gradient(solT['Mloss'])/np.gradient(solT['t'])#Inoue追加変更
        solT['L'] = solT['Md']*solT['Ma']/(solT['Md']+solT['Ma']) * np.sqrt( self.G*(solT['Md']+solT['Ma'])*solT['a'] )
        solT['RaccoverRa'] = (0.04948-0.03815*np.log10(solT['Md']/solT['Ma'])+0.04752*np.log10(solT['Md']/solT['Ma'])**2-0.006973*np.log10(solT['Md']/solT['Ma'])**3)*solT['a']/solT['Ra']
        
        
        if return_ivp==False:
            return solT[['t','Md','Rd','Ma','Ra','a','dMddt','dMadt','dMlossdt','dMedddt','RaccoverRa','Mloss','L']]
        else:
            return solT[['t','Md','Rd','Ma','Ra','a','dMddt','dMadt','dMlossdt','dMedddt','RaccoverRa','Mloss','L']], ivp







class CircumbinaryTorus:
    """ 
    Class to model analytic, constant angular momentum circumbinary torus in hydrostatic equilibrium

    torus parameters are:
        K,gamma: P=K*rho^gamma, polytropic eos for the torus gas  
        l = specific angular momentum 
        GM = central mass*G
        R0 = R at which density vanishes (outer radius)
    """

    def __init__(self,
                 RLOFsol=None,Ggrav=6.674e-8,
                 M=1.,K=1.,gamma=4./3.,l=2.,R0=100.):

        if RLOFsol == None:
            print("manually initializing CircumbinaryTorus with supplied params")
            self.GM = float(Ggrav*M)
            self.K = float(K)
            self.gamma = float(gamma)
            self.l = float(l)
            self.R0 = float(R0)
        else:
            print("initializing CircumbinaryTorus based on RLOF integration")
            sol = RLOFsol.copy()

            self.GM = Ggrav * (sol['Md'] + sol['Ma'])[-1]

            # set gamma, R0
            self.gamma = 4./3.
            self.R0 = self.__R0_approx( sol['Ma'][0]/sol['Md'][0] )*sol['Rd'][0]

            # set l based on solution from RLOF
            self.Mtorus = (sol['Md'] + sol['Ma'])[0] - (sol['Md'] + sol['Ma'])[-1]
            self.Ltorus = sol['L'][0] - sol['L'][-1]
            self.l = self.Ltorus/self.Mtorus

            # set K so that Mtorus is correct
            self.K = 1.0
            npoints = 1000
            RR,zz = np.meshgrid(np.linspace(0,1.01*self.R0,npoints),np.linspace(0,1.01*self.R0,npoints))
            dA = (RR[0,1]-RR[0,0])*(zz[1,0]-zz[0,0])
            MK1 = np.sum(4*np.pi*RR*self.rho_torus(RR,zz)*dA)
            self.K = (MK1/self.Mtorus)**(self.gamma-1.0)

            print("Torus Params: ")
            print(" K = ",self.K)
            print(" GM = ",self.GM)
            print(" gamma =",self.gamma)
            print(" l = ",self.l)
            print(" R0 = ",self.R0)
  
            
            
            
        
    def __R0_approx(self,q):
        """ simple power law best fit to simulation results """ 
        return 200.0 * q**0.64

        
    def rho_torus(self,R,z):
        """
        definition of a constant angular momentum torus in HSE. parameters:
        R,z cylindrical coords
        """
        r = np.sqrt(R**2 + z**2)
        dens = ((self.gamma-1.)/(self.K*self.gamma) * (self.GM/r - self.l**2/(2*R**2) - self.GM/self.R0 + self.l**2/(2*self.R0**2)))**(1./(self.gamma-1))
        dens = np.where(R>0,dens,0.0)
        return np.nan_to_num(dens)


    def press_torus(self,R,z):
        return self.K*self.rho_torus(R,z)**self.gamma


    def vphi_torus(self,R,z):
        return np.where( rho_torus(R,z) > 0, self.l / R, 0.0)
