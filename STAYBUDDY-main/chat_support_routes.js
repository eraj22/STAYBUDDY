const text=(v,max=4000)=>typeof v==='string'?v.trim().slice(0,max):'';
// Complaint comments from the chat assistant.
function registerChatSupportRoutes({app,pool,requireAuth,requireRole,isValidInt}) {
  app.post('/api/chat/complaints/:id/comments',requireAuth,requireRole('student'),async(req,res)=>{
    const content=text(req.body?.message,2000),id=Number(req.params.id);
    if(!content||!isValidInt(id))return res.status(400).json({error:'Valid complaint id and message required'});
    const comment=await pool.query(`INSERT INTO chatbot_complaint_comments(complaint_id,user_id,content)
      SELECT id,$2,$3 FROM complaints WHERE id=$1 AND user_id=$2 RETURNING *`,[id,req.user.id,content]);
    if(!comment.rowCount)return res.status(404).json({error:'Complaint not found'});
    res.status(201).json({comment:comment.rows[0]});
  });
  app.get('/api/chat/complaints/:id/comments',requireAuth,async(req,res)=>{
    const id=Number(req.params.id);
    if(!isValidInt(id))return res.status(400).json({error:'Invalid complaint id'});
    const access=await pool.query(`SELECT c.id FROM complaints c WHERE c.id=$1 AND
      (c.user_id=$2 OR ($3='warden' AND EXISTS(SELECT 1 FROM warden_assignments WHERE hostel_id=c.hostel_id AND warden_user_id=$2))
      OR ($3='owner' AND EXISTS(SELECT 1 FROM hostel_owners WHERE hostel_id=c.hostel_id AND owner_user_id=$2)))`,[id,req.user.id,req.user.role]);
    if(!access.rowCount)return res.status(404).json({error:'Complaint not found'});
    res.json({comments:(await pool.query('SELECT * FROM chatbot_complaint_comments WHERE complaint_id=$1 ORDER BY created_at,id',[id])).rows});
  });
}
module.exports={registerChatSupportRoutes};
