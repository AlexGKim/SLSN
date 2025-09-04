data {
    int<lower=1> N1;    
    int<lower=1> N2;     
    real t1[N1];           
    real t2[N2];        
    real flux1[N1];       
    real flux2[N2];       
    real err1[N1];      
    real err2[N2];       
}

parameters {
    real<lower=0> N_param1;   
    real<lower=0> N_param2;  
    real b1;                  
    real b2;                  
    real<lower=0> sigma1;     
    real<lower=0> sigma2;     
    real C1_1;                
    real C1_2;                
    real C2_1;
    real C2_2;
    real C3_1;
    real C3_2;
    real C4_1;
    real C4_2;
    real<lower=0> mu;        
    real<lower=0> delta_t;            
}

model {
    real t_max1 = max(t1);                     
    real t_max2 = max(t2);                    
    real t_min1 = min(t1);                    
    real t_min2 = min(t2);                    
    real t1_s[N1];
    real t2_s[N2];
    real t1_shifted[N1];
    real t2_shifted[N2];
    real F1[N1];                              
    real F2[N2];                              
    real F1_shifted[N1];                      
    real F2_shifted[N2];                      
    real F1_final[N1];                        
    real F2_final[N2];                        
    real t_max_min;               
    t_max_min = (t_max1 < t_max2) ? t_max1 : t_max2;
    
    // ===== priors =====
    
    N_param1 ~ normal(350, 75);
    N_param2 ~ normal(350, 75);
    b1 ~ normal(3.5, 1.0);
    b2 ~ normal(3.5, 1.0);
    sigma1 ~ lognormal(-0.7, 0.5);
    sigma2 ~ lognormal(-0.7, 0.5);
    C1_1 ~ normal(-25, 7);
    C1_2 ~ normal(-25, 7);
    C2_1 ~ normal(-20, 7);
    C2_2 ~ normal(-20, 7);
    C3_1 ~ normal(-15, 7);
    C3_2 ~ normal(-15, 7);
    C4_1 ~ normal(-10, 7);
    C4_2 ~ normal(-10, 7);
    mu ~ lognormal(log(1), 0.8);                     
    // delta_t ~ normal(0, 2);  
    delta_t ~ uniform(1e-6, t_max_min); 

    // First set
    for (i in 1:N1) {
        t1_s[i] = t1[i] / t_max1 - 1;
        //t1_s[i] = 1 - 2 * ((t_max1 - t1[i]) / (t_max1 - t_min1));
        F1[i] = N_param1 * (1 / t1[i]) * exp(-0.5 * square(log(t1[i]) - b1) / square(sigma1)) 
                * (1 + C1_1 * t1_s[i]
                     + C2_1 * (2 * t1_s[i]^2 - 1)
                     + C3_1 * (4 * t1_s[i]^3 - 3 * t1_s[i])
                     + C4_1 * (8 * t1_s[i]^4 - 8 * t1_s[i]^2 + 1));
        
        if (t1[i] - delta_t > 0) {
            t1_shifted[i] = (t1[i] - delta_t) / t_max1 - 1;
            //t1_shifted[i] = 1 - 2 * ((t_max1 - (t1[i] - delta_t)) / (t_max1 - t_min1));
            F1_shifted[i] = N_param1 * (1 / (t1[i] - delta_t)) 
                           * exp(-0.5 * square(log(t1[i] - delta_t) - b1) / square(sigma1)) 
                           * (1 + C1_1 * t1_shifted[i]
                                + C2_1 * (2 * t1_shifted[i]^2 - 1)
                                + C3_1 * (4 * t1_shifted[i]^3 - 3 * t1_shifted[i])
                                + C4_1 * (8 * t1_shifted[i]^4 - 8 * t1_shifted[i]^2 + 1));
        } else {
            F1_shifted[i] = 0;
        }
        F1_final[i] = F1[i] + mu * F1_shifted[i];
    }

    // Second set
    for (i in 1:N2) {
        t2_s[i] = t2[i] / t_max2 - 1;
        //t2_s[i] = 1 - 2 * ((t_max2 - t2[i]) / (t_max2 - t_min2));
        F2[i] = N_param2 * (1 / t2[i]) * exp(-0.5 * square(log(t2[i]) - b2) / square(sigma2)) 
                * (1 + C1_2 * t2_s[i]
                     + C2_2 * (2 * t2_s[i]^2 - 1)
                     + C3_2 * (4 * t2_s[i]^3 - 3 * t2_s[i])
                     + C4_2 * (8 * t2_s[i]^4 - 8 * t2_s[i]^2 + 1));
        
        if (t2[i] - delta_t > 0) {
            t2_shifted[i] = (t2[i] - delta_t) / t_max2 - 1;
            //t2_shifted[i] = 1 - 2 * ((t_max2 - (t2[i] - delta_t)) / (t_max2 - t_min2));
            F2_shifted[i] = N_param2 * (1 / (t2[i] - delta_t)) 
                           * exp(-0.5 * square(log(t2[i] - delta_t) - b2) / square(sigma2)) 
                           * (1 + C1_2 * t2_shifted[i]
                                + C2_2 * (2 * t2_shifted[i]^2 - 1)
                                + C3_2 * (4 * t2_shifted[i]^3 - 3 * t2_shifted[i])
                                + C4_2 * (8 * t2_shifted[i]^4 - 8 * t2_shifted[i]^2 + 1));
        } else {
            F2_shifted[i] = 0;
        }
        F2_final[i] = F2[i] + mu * F2_shifted[i];
    }


    flux1 ~ normal(F1_final, err1);
    flux2 ~ normal(F2_final, err2);
}
