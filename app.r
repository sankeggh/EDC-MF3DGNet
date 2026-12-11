envchek <- function(){
	pkg <- c("ggpubr","rstatix","dplyr","tidyr","ggbreak","plotrix","data.table",
			"ggprism","xlsx","shiny","venn","shinythemes","disgenet2r","cowplot","shinyjs",
			"clusterProfiler","ggplot2","enrichplot","igraph","xlsx","markdown","shinydashboard",
			"shinydisconnect","shinycssloaders","shinysky","shinyWidgets")
	for(n in 1:length(pkg)){
		if(require(pkg[n],character.only = TRUE)){
			print(paste0("Successfully loaded package: ",pkg[n]))
		} else {
			print(paste0(pkg[n]," package not found, attempting to install..."))
			install.packages(pkg[n])
			if(require(pkg[n],character.only = TRUE)){
				print(paste0(pkg[n]," successfully installed and loaded"))
			}else{
				stop(paste0(pkg[n]," installation failed"))
			}
		}
	}
}

envchek()

file3_path <- "NR_Binding_data.rar"
file4_path <- "NR_Agonist_data.rar"
file5_path <- "NR_Antagonist.rar"
file6_path <- "NR_Activate_data.rar"
file7_path <- "EDC_KE_data.rar"
file8_path <- "EDC_AO_data.rar"
file9_path <- "function_code.py"

file3_info <- "NR_Binding_data.rar:"
file3_desc <- "Chemical–nuclear receptor binding interaction dataset, with interaction modes including binding and inactive. 
				chemical information includes PubChem CID, canonical SMILES, and Chemical name."

file4_info <- "NR_Agonist_data.rar:"
file4_desc <- "Chemical–nuclear receptor agonist interaction dataset, with interaction modes including agonist and inactive. 
			Chemical information includes PubChem CID, canonical SMILES, and Chemical name."

file5_info <- "NR_Antagonist.rar:"
file5_desc <- "Chemical–nuclear receptor antagonist interaction dataset, with interaction modes including antagonist and inactive. 
			Chemical information includes PubChem CID, canonical SMILES, and Chemical name."

file6_info <- "NR_Activate_data.rar:"
file6_desc <- "Chemical–nuclear receptor interaction dataset, with interaction modes including activate and inactive. 
			Chemical information includes PubChem CID, canonical SMILES, and Chemical name."

file7_info <- "EDC_KE_data.rar:"
file7_desc <- "Interaction Data for Chemicals with EDC-associated Molecular Initiating Events and Hub Key Events.
			Chemical information includes PubChem CID, canonical SMILES, and Chemical name."

file8_info <- "EDC_AO_data.rar:"
file8_desc <- "Interaction Data for Chemicals with EDC-associated Adverse Outcomes.
			Chemical information includes PubChem CID, canonical SMILES, and Chemical name."
			
file9_info <- "function_code.py:"
file9_desc <- "Key function code of this project."
			

library(reticulate)
library(tidyverse)
python_path <- Sys.getenv("PYTHON_PATH", unset = Sys.which("python3"))
if (nzchar(python_path)) {
	use_python(python_path, required = FALSE)
}
source_python("./shiny_python_chem2.py")
py_run_string("import torch.nn.functional as F")
py_run_string("import pandas as pd")


ui <- navbarPage(title = div(style = "color: white; font-size: 26px;", "EDC"),
			tags$head(
			tags$style(HTML('
			.navbar-default {
				background-color: #00561F;
			}
	  
			.navbar-default .navbar-nav > li > a {
				color: #00561F;
			}
      
			.navbar-default .navbar-nav > .active > a {
				background-color: #00561F;
				color: white;
			}
	  
			.navbar-default .navbar-nav > li > a {
				font-size: 24px;
			}
	  
			.navbar-default .navbar-nav > li > a {
				color: white;
			}
      
			.navbar-default .navbar-nav > li > a:hover {
				color: 	#FF5151;
			}
			
			.responsive-card {
				transition: transform 0.3s; 
				margin-bottom: 3vh;
			}
			.responsive-card:hover {
				transform: scale(1.02);
			}
			.stats-card {
				min-height: 10vh;
				display: flex;
				flex-direction: column;
				justify-content: center;
			}
  
			body { margin: 0; }
			.tab-panel { overflow: visible; }
			'))
		),
		tabPanel("Home", 
			style = "
					padding: 0 !important;
					margin: 0 !important;
					overflow-y: auto;
				",
				
			div(
				style = paste(
					"background-image: url('home_fig_4.jpg');",
					"background-size: cover;",
					"background-repeat: no-repeat;",
					"background-attachment: fixed;",
					"min-height: 50vh;",
					"padding: 0 !important;",
					"margin: 0 !important;"
				),
				fluidPage(
					style = "padding: 0; margin: 0;",
					fluidRow(
						column(
							width = 12,
							div(
								style = "padding-top: 6vh; padding-bottom: 6vh;",
								h1(
									"Computational Platform for Endocrine-disrupting chemical(EDC) Prediction via Multi-dimensional Feature-fused Graph Neural Networks",
									style = paste(
										"font-size: calc(24px + 2vw);",
										"color: white;",
										"text-align: center;",
										"text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.5);",
										"font-family: 'Arial, Helvetica, sans-serif';",
										"margin: 0;"
									)
								),
								HTML("<br>"),
								h2(
									"Predicting Endocrine Disrupting Properties of Chemicals Using MF3DGNet(Multi-Feature Fusion 3D Graph Neural Network)", 
									style = paste(
										"font-size: calc(12px + 1vw);",
										"color: white;",
										"text-align: center;",
										"font-family: 'Arial, Helvetica, sans-serif';"
									)
								)
							)
						)
					),
					br(),
					fluidRow(
						style = "padding: 0 5%;",
						column(
							width = 6,
							div(
								class = "responsive-card",
								style = "background-color: #09D7A4; color: black; border: 2px solid #00509E; border-radius: 10px; padding: 15px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);",
								h3(
									icon("microchip", style = "font-size: 20px; margin-right: 10px; color: #00509E;"),
									"Screening of Potential EDC",
									style = "margin: 0; font-weight: bold; font-size: 18px;"
								),
								tags$p(
									"A potential EDC prediction model based on MIE (NR-MIE and nonNR-MIE) and endocrine-disrupting AO",
									style = "font-size: 14px; color: black; margin-top: 10px;"
								)
							)
						),
						column(
							width = 6,
							div(
								class = "responsive-card",
								style = "background-color: #D6EAF8; color: black; border: 2px solid #00509E; border-radius: 10px; padding: 15px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);",
								h3(
									icon("radar", style = "font-size: 20px; margin-right: 10px; color: #00509E;"),
									"Key mechanism node prediction model",
									style = "margin: 0; font-weight: bold; font-size: 18px;"
								),
								tags$p(
									"An EDC key toxicity mechanism node prediction model leveraging hub KE",
									style = "font-size: 14px; color: black; margin-top: 10px;"
								)
							)
						)
					)
				)
			),
			fluidPage(
				br(),
				fluidRow(
					style = "padding: 0 5%;",
					column(
						class = "stats-card",
						width = 12,
						h2(
							"EDCs Predict",
							style = "color: #00509E; font-weight: bold; font-size: calc(16px + 1vw); text-align: left; margin: 15px 15px 20px 15px;"
						)
					)
				),
				fluidRow(
					style = "padding: 0 5%;",
					column(
						width = 4,
						div(
							class = "responsive-card",
							style = "background-color: #D5F5E3; color: black; border: 2px solid #117A65; border-radius: 10px; padding: 15px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);",
							h3(
								icon("dna", style = "font-size: 40px; margin-right: 10px; color: #117A65;"),
								"20",
								style = "margin: 0; font-weight: bold; font-size: 20px;"
							),
							tags$p(
								"Nuclear Receptors",
								style = "font-size: 16px; color: black; margin-top: 10px;"
							)
						)
					),
					column(
						width = 4,						
						div(
							class = "responsive-card",
							style = "background-color: #82E0AA; color: black; border: 2px solid #117A65; border-radius: 10px; padding: 15px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);",
							h3(
								icon("flask", style = "font-size: 40px; margin-right: 10px; color: #117A65;"),
								"5",
								style = "margin: 0; font-weight: bold; font-size: 20px;"
							),
							tags$p(
								"nonNR-MIE, Key Event, and AO",
								style = "font-size: 16px; color: black; margin-top: 10px;"
							)
						)
					), 
					column(
						width = 4,						
						div(
							class = "responsive-card",
							style = "background-color: #13CDB4; color: black; border: 2px solid #117A65; border-radius: 10px; padding: 15px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);",
							h3(
								icon("bolt", style = "font-size: 40px; margin-right: 10px; color: #117A65;"),
								"4",
								style = "margin: 0; font-weight: bold; font-size: 18px;"
							),
							tags$p(
								"Binding, Agonist, Antagonist, Active",
								style = "font-size: 14px; color: black; margin-top: 10px;"
							)
						)
					)
				)		
			),
			fluidPage(
				br(),
				fluidRow(
					style = "padding: 0 5%;",
					column(
						class = "stats-card",
						width = 12,
						h1(
							"MF3DGNet",
							style = "color: #00509E; font-weight: bold; font-size: calc(16px + 1vw); text-align: left; margin: 15px 15px 20px 15px;"
						),
						h2(
							"Multi-Feature and 3D Geometry-integrated Graph Neural Network",
							style = "color: black; font-weight: bold; font-size: calc(12px + 1vw); text-align: left; margin: 15px 15px 20px 15px;"
						)
					)
				),
				fluidRow(
					style = "padding: 0 5%;",
					column(
						width = 12,
						div(
							style = "text-align: center; max-width: 800px; margin: 0 auto;",
							tags$img(
								src = "MF3DGNet.jpg",
								style = "width: 100%;
										height: auto;
										max-width: 1000px;
										box-shadow: 0 4px 8px rgba(0,0,0,0.2);
										border-radius: 10px;",
										alt = "Model Architecture Diagram"
							)
						)
					)
				)
			),
			icon = icon("home")
		),
		
		tabPanel("EDC-MF3DGNet",
			fluidPage(
				useShinyjs(),
				tags$head(
					tags$style(HTML("						
					
						.btn-primary {
							background-color: #00561F;
							border-color: #FFFFFF;
						}
						.btn-primary:hover {
							background-color: #FF5151;
							border-color: #FFFFFF;
						}
						.top-offset {
							margin-top: 10px;
						}	

						.sidebar-layout-container {
							display: flex;
							flex-wrap: nowrap;
							position: relative;
							width: 100vw;
							min-height: 100vh;
						}
						
						.fixed-sidebar {
							position: fixed;
							width: 60vw;
							height: 100vh;
							left: 0;
							top: 2;
						}
						.main-panel {
							margin-left: 60vw;
							width: 40%;
						}
						
						#nrmd .checkbox-inline {
							width: 160px;
							margin-right: 50px;
						}
				
						.custom-label-box {
							display: inline-block;
							border: 0.1px solid #00561F !important;
							background: #48D1CC !important;
							padding: 5px 10px !important;
							border-radius: 10px !important;
							margin: 10px 0 !important;
							width: 400px !important;
							font-weight: bold; 
							color: #2D3436; 
							text-align: center;
						}
				
						#bdnrmd label { 
							font-size: 20px;
							color: #333;
						}
						#bdnrmd {
							width: 100%;
							display: flex;
							flex-wrap: wrap;
							gap: 10px;
						}
						#bdnrmd .checkbox-inline {
							flex: 0 0 calc(20% - 10px);
							margin: 0;
							box-sizing: border-box;
						}
						
						#agnrmd label { 
							font-size: 20px;
							color: #333;
						}
						#agnrmd {
							width: 100%;
							display: flex;
							flex-wrap: wrap;
							gap: 10px;
						}
						#agnrmd .checkbox-inline {
							flex: 0 0 calc(20% - 10px);
							margin: 0;
							box-sizing: border-box;
						}
						
						#antnrmd label { 
							font-size: 20px;
							color: #333;
						}
						#antnrmd {
							width: 100%;
							display: flex;
							flex-wrap: wrap;
							gap: 10px;
						}
						#antnrmd .checkbox-inline {
							flex: 0 0 calc(20% - 10px);
							margin: 0;
							box-sizing: border-box;
						}
				
						#kemd .checkbox-inline {
							width: 160px;
							margin-right: 50px;
						}
						#kemd label { 
							font-size: 20px;
							color: #333;
						}
						#kemd {
							width: 100%;
							display: flex;
							flex-wrap: wrap;
							gap: 10px;
						}
						#kemd .checkbox-inline {
							flex: 0 0 calc(20% - 10px);
							margin: 0;
							box-sizing: border-box;
						}
				
						#ogmd .checkbox-inline {
							width: 160px;
							margin-right: 50px;
						}
						#ogmd label { 
							font-size: 20px;
							color: #333;
						}
						#ogmd {
							width: 100%;
							display: flex;
							flex-wrap: wrap;
							gap: 10px;
						}
						#ogmd .checkbox-inline {
							flex: 0 0 calc(20% - 10px);
							margin: 0;
							box-sizing: border-box;
						}	
				
						.shiny-progress-notification {
							width: 420px !important;
							min-height: 180px !important;
							left: 50% !important;
							top: 40% !important;
							transform: translateX(-50%);
							background: rgba(255,255,255,1);
							border-radius: 12px;
							box-shadow: 0 6px 20px rgba(0,0,0,0.15);
							border: 1px solid #d0d0d0;
							padding: 25px;
							position: fixed;
							z-index: 9999;
						}

						.shiny-progress-notification .progress {
							height: 24px !important;
							margin: 20px 0;
							border-radius: 12px;
							background-color: #f0f0f0;
							box-shadow: inset 0 3px 6px rgba(0,0,0,0.1);
						}

						.shiny-progress-notification .progress-bar {
							background-color: #2ecc71 !important;
							border-radius: 12px;
							transition: width 0.4s cubic-bezier(0.4, 0, 0.2, 1);
							box-shadow: 3px 0 10px rgba(46,204,113,0.4);
						}

						.shiny-progress-notification .btn-default {
							position: absolute;
							right: 20px;
							top: 20px;
							color: #e74c3c !important;
							border: none;
							background: rgba(231,76,60,0.1) !important;
							font-size: 20px !important;
							padding: 8px 12px !important;
							border-radius: 50%;
							width: 40px;
							height: 40px;
							display: flex;
							align-items: center;
							justify-content: center;
							transition: all 0.3s ease;
							z-index: 10000;
						}	
					"))
				),
				sidebarLayout(
					position = "left",
					fluid = FALSE,
					sidebarPanel(
						width = 8,
						class = "fixed-sidebar",
						fluidRow(
							column(
								width = 4,
								offset = 0,
								align = "left",					
								includeHTML("./www/jsme_smile_app.html"),
								actionButton("get_smiles", label = "Get SMILES", class = "btn-primary",
									style = "width: 180px; font-size: 20px; font-family: 'Arial', sans-serif; font-weight: bold; text-align: center;"),
								br(),
								br(),
								br(),
								textAreaInput(inputId = "smiles_input", 
									label = "Inputting a SMILES (Single: n=1, Batch: n<50)",
									value = "",
									width = "500px",
									height = "200px",
									rows = 10,
									resize = NULL,
									placeholder = "Enter or paste SMILES here"
								),
								br(),
								radioButtons("predtype", label = "Select Prediction Type:",
                                                choices = c("SinglePrediction", "BatchPrediction"),
                                                selected = "SinglePrediction"),
												inline = TRUE
							),
							column(
								width = 4,
								offset = 2,
								class = "top-offset",
								checkboxGroupInput(
									inputId = "bdnrmd", 
									label = div("Select NR-MIE Binding Model", class = "custom-label-box"),
									choices = c("ERα", "ERβ", "AR", "PGR", "RXR", "GR", "FXR", "PPARα", "PPARβ", "PPARγ", "PXR"),
									selected = "",
									inline = TRUE
								)
							),
							column(
								width = 4,
								offset = 2,
								class = "top-offset",
								checkboxGroupInput(
									inputId = "agnrmd", 
									label = div("Select NR-MIE Agonist Model", class = "custom-label-box"),
									choices = c("ERα", "ERβ", "AR", "PGR", "GR", "FXR", "PPARβ", "PPARγ", "PXR","RXR"),
									selected = "",
									inline = TRUE
								)
							),
							column(
								width = 4,
								offset = 2,
								class = "top-offset",
								checkboxGroupInput(
									inputId = "antnrmd", 
									label = div("Select NR-MIE Antagonist Model", class = "custom-label-box"),
									choices = c("ERα", "ERβ", "AR", "PGR", "GR", "FXR", "PPARβ", "PPARγ"),
									selected = "",
									inline = TRUE
								)
							),
							column(
								width = 4,
								offset = 2,
								class = "top-offset",
								checkboxGroupInput(
									inputId = "kemd", 
									label = div( "Select nonNR-MIE Model(Increase/Active)", class = "custom-label-box"),
									choices = c("OxidatStress", "dnaDamage"),
									selected = "",
									inline = TRUE
								)
							),							
							column(
								width = 4,
								offset = 2,
								class = "top-offset",
								checkboxGroupInput(
									inputId = "ogmd", 
									label = div("Select hub-KE and AO", class = "custom-label-box"),
									choices = c("Apoptosis", "p53Pathway", "Endocrine"),
									selected = "",
									inline = TRUE
								),
								br(),
								actionButton("predict", label = "Predict", class = "btn-primary", 
									style = "width: 180px; font-size: 20px; font-family: 'Arial', sans-serif; font-weight: bold; text-align: center;"),
							),

							
						)
					),
					mainPanel(
						width = 4,
						class = "main-panel",
						tabsetPanel(
							tabPanel("Predict Result", tableOutput("batchpredict"), br(), uiOutput("batch_download")),
							tabPanel("Bar Plot",
								fluidPage(
									fluidRow(
										column(
											width = 12,
											plotOutput("predictplot",width = "100%", height = "auto"), 
										)
									),
									fluidRow(
										column(
											width = 12,	align = "right",										
											downloadButton('downloadPredictPlot', label = "Download Bar Plot",class = "btn-primary",
												style = "width: 200px; font-size: 14px; font-family: 'Arial', sans-serif; text-align: center;")
										)
									)
								)
							),
							tabPanel("Structure Plot",
								fluidPage(
									fluidRow(
										column(
											width = 12,
											plotOutput("structplot",width = "100%", height = "auto"), 
										)
									),
									fluidRow(
										column(
											width = 12,	align = "right",										
											downloadButton('downloadStructPlot', label = "Download Structure Plot",class = "btn-primary",
												style = "width: 200px; font-size: 14px; font-family: 'Arial', sans-serif; text-align: center;")
										)
									)
								)
							)							
						)
					)
				)
			)
			,icon = icon("atom") 
		),
				
		tabPanel("Downloads",icon = icon("download"),
			fluidPage(
				useShinyjs(),
				tags