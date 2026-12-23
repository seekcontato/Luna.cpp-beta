#include "luna/agente.h"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
namespace fs = std::filesystem;
namespace luna {
static std::string trim(std::string s){ size_t a=0; while(a<s.size()&&std::isspace((unsigned char)s[a]))a++; size_t b=s.size(); while(b>a&&std::isspace((unsigned char)s[b-1]))b--; return s.substr(a,b-a); }
static std::string corta(std::string s,size_t n=3000){ if(s.size()>n){s.resize(n); s+="\n[...cortado]";} return s; }
ChamadaFerramenta parse_ferramenta(const std::string& t){
  ChamadaFerramenta c; auto i=t.find("<ferramenta>");
  if(i==std::string::npos){ // modelo pequeno as vezes responde so "ler:nota.txt"
    std::string linha=trim(t.substr(0,t.find('\n')));
    for(const char* n:{"listar","ler","buscar","hora"}){ std::string pre=std::string(n)+":";
      if(linha.rfind(pre,0)==0){ c.achou=true; c.nome=n; c.argumento=trim(linha.substr(pre.size())); return c; } }
    return c; }
  auto j=t.find("</ferramenta>",i); if(j==std::string::npos) return c;
  std::string dentro=trim(t.substr(i+12,j-(i+12))); auto p=dentro.find(':');
  c.nome=trim(p==std::string::npos?dentro:dentro.substr(0,p));
  c.argumento=p==std::string::npos?"":trim(dentro.substr(p+1));
  for(auto&ch:c.nome) ch=std::tolower((unsigned char)ch);
  c.achou=!c.nome.empty(); return c;
}
static bool dentro_da_base(const fs::path& base,const fs::path& alvo){
  std::error_code ec; auto b=fs::weakly_canonical(base,ec); auto a=fs::weakly_canonical(alvo,ec);
  std::string bs=b.string(), as=a.string();
  return as==bs || (as.size()>bs.size() && as.compare(0,bs.size(),bs)==0 && as[bs.size()]=='/');
}
std::string executar_ferramenta(const std::string& pasta_base,const std::string& nome,const std::string& arg){
  fs::path base=pasta_base.empty()?".":pasta_base; std::error_code ec;
  if(nome=="listar"){
    fs::path dir=arg.empty()?base:base/arg;
    if(!dentro_da_base(base,dir)) return "erro: fora da pasta permitida";
    std::ostringstream o; int n=0;
    for(auto&e:fs::directory_iterator(dir,ec)){ if(n++>=100){o<<"[...mais arquivos]\n";break;} o<<(e.is_directory(ec)?"[pasta] ":"")<<e.path().filename().string()<<"\n"; }
    return ec?"erro: nao consegui listar (se era um arquivo, use ler:)":corta(o.str().empty()?"(pasta vazia)":o.str());
  }
  if(nome=="ler"){
    fs::path f=base/arg;
    if(arg.empty()||!dentro_da_base(base,f)) return "erro: caminho fora da pasta permitida";
    std::ifstream in(f,std::ios::binary); if(!in) return "erro: arquivo nao encontrado";
    std::ostringstream o; o<<in.rdbuf(); return corta(o.str());
  }
  if(nome=="buscar"){
    if(arg.empty()) return "erro: buscar precisa de um termo";
    std::ostringstream o; int achados=0;
    for(auto it=fs::recursive_directory_iterator(base,ec); !ec && it!=fs::recursive_directory_iterator(); it.increment(ec)){
      if(achados>=30) break; if(!it->is_regular_file(ec)) continue;
      if(it->file_size(ec)>512*1024) continue;
      std::ifstream in(it->path()); std::string linha; int nl=0;
      while(std::getline(in,linha)){ nl++; if(linha.find(arg)!=std::string::npos){ o<<fs::relative(it->path(),base,ec).string()<<":"<<nl<<": "<<linha.substr(0,160)<<"\n"; if(++achados>=30) break; } }
    }
    return achados?corta(o.str()):"nenhum resultado para: "+arg;
  }
  if(nome=="hora"){ std::time_t t=std::time(nullptr); char buf[64]; std::strftime(buf,sizeof buf,"%d/%m/%Y %H:%M",std::localtime(&t)); return buf; }
  return "erro: ferramenta desconhecida '"+nome+"'. Use listar, ler, buscar ou hora.";
}
std::string instrucoes_agente(){
  return "Voce e um agente local com ferramentas de leitura. REGRA: se a tarefa pede conteudo de arquivo, lista de arquivos ou busca, sua PRIMEIRA resposta deve ser SOMENTE a linha da ferramenta, sem nenhuma outra palavra.\n"
         "Exemplos:\nTarefa: leia nota.txt\nResposta: <ferramenta>ler:nota.txt</ferramenta>\n"
         "Tarefa: quais arquivos tem aqui?\nResposta: <ferramenta>listar:</ferramenta>\n"
         "Tarefa: procure a palavra gato\nResposta: <ferramenta>buscar:gato</ferramenta>\n"
         "Ferramentas: listar, ler:arquivo, buscar:termo, hora. Depois do resultado, responda em portugues, curto, sem inventar.";
}
}
