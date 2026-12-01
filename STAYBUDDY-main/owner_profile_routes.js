function fail(message, status = 400) { return Object.assign(new Error(message), { status }); }
function normalizeProfilePatch(body, { isValidHostelPhone, isValidHostelEmail }) {
  const json = new Set(['amenities','facilities','rules','mess_info','media','room_types_available']);
  const text = new Set(['name','hostel_type','city','address','university','description','area','contact_phone','contact_email']);
  const numeric = new Set(['latitude','longitude','single_room_price','double_room_price','dorm_room_price','floors']);
  const entries = Object.entries(body).filter(([key,value]) => value !== undefined && (json.has(key)||text.has(key)||numeric.has(key)||key==='publication_status'));
  if (!entries.length && body.attendance_boundary == null) throw fail('No editable hostel fields supplied.');
  const normalized = entries.map(([key,value]) => {
    if (['name','hostel_type','city','address'].includes(key) && (value == null || !String(value).trim())) throw fail(`${key} cannot be empty.`);
    if (numeric.has(key) && value != null && !Number.isFinite(Number(value))) throw fail(`${key} must be numeric.`);
    if (key==='floors' && (!Number.isInteger(Number(value))||Number(value)<1)) throw fail('floors must be a positive integer.');
    if (key.endsWith('_price') && Number(value)<0) throw fail(`${key} cannot be negative.`);
    if (key==='latitude' && Math.abs(Number(value))>90) throw fail('Invalid latitude.');
    if (key==='longitude' && Math.abs(Number(value))>180) throw fail('Invalid longitude.');
    if (key==='contact_phone' && !isValidHostelPhone(value)) throw fail('Hostel phone must be 03XXXXXXXXX or +923XXXXXXXXX.');
    if (key==='contact_email' && !isValidHostelEmail(value)) throw fail('Enter a valid hostel email address.');
    // Owners can only pause (suspended) or resume (published) a hostel; going
    // live for the first time is decided by the admin's approval.
    if (key==='publication_status' && !['published','suspended'].includes(value)) throw fail('Invalid hostel status.');
    if (json.has(key) && (key==='mess_info' ? !value || typeof value!=='object' || Array.isArray(value) : !Array.isArray(value))) throw fail(`${key} has an invalid format.`);
    if (key==='media' && (value.length>6 || value.some(item=>!item || typeof item!=='object' || (typeof item.data_url==='string' && item.data_url.length>14000000)))) throw fail('Use up to 6 photos or videos. Photos must be 1.5 MB or smaller; videos must be 10 MB or smaller.');
    return [key, json.has(key)?JSON.stringify(value):numeric.has(key)?value==null?null:Number(value):value==null?null:String(value).trim()];
  });
  let boundary;
  if (body.attendance_boundary != null) {
    if (!Array.isArray(body.attendance_boundary)||body.attendance_boundary.length<3||body.attendance_boundary.length>30) throw fail('Mark between 3 and 30 attendance boundary points.');
    boundary = body.attendance_boundary.map(p=>({latitude:Number(p?.latitude),longitude:Number(p?.longitude)}));
    if (boundary.some(p=>!Number.isFinite(p.latitude)||!Number.isFinite(p.longitude)||Math.abs(p.latitude)>90||Math.abs(p.longitude)>180)) throw fail('Invalid attendance boundary coordinates.');
  }
  return { entries:normalized, json, boundary };
}

function registerOwnerProfileRoutes(app, deps) {
  const { pool, requireAuth, requireRole, ready }=deps;
  app.patch('/api/owner/hostels/:id',requireAuth,requireRole('owner'),async(req,res)=>{
    let client;
    try {
      await ready;
      const id=Number(req.params.id);
      if(!Number.isInteger(id)||id<1)throw fail('Invalid hostel id.');
      const patch=normalizeProfilePatch(req.body,deps);
      client=await pool.connect();
      await client.query('BEGIN');
      const owned=await client.query(`SELECT h.id,h.verified FROM hostels h WHERE h.id=$1 AND EXISTS
        (SELECT 1 FROM hostel_owners ho WHERE ho.hostel_id=h.id AND ho.owner_user_id=$2) FOR UPDATE OF h`,[id,req.user.id]);
      if(!owned.rowCount)throw fail('Hostel not found.',404);
      const statusChange=patch.entries.find(([key])=>key==='publication_status');
      if(statusChange && !owned.rows[0].verified)
        throw fail('This hostel is waiting for StayBuddy verification. It will be published automatically once the admin approves it.',409);
      const assignments=patch.entries.map(([key],i)=>key==='mess_info'
        ? `mess_info=COALESCE(mess_info,'{}'::jsonb)||$${i+1}::jsonb`
        : `${key}=$${i+1}${patch.json.has(key)?'::jsonb':''}`);
      const values=patch.entries.map(([,value])=>value);
      assignments.push('updated_at=NOW()');
      const result=await client.query(`UPDATE hostels SET ${assignments.join(',')} WHERE id=$${values.length+1} RETURNING *`,[...values,id]);
      if(patch.boundary)await client.query(`INSERT INTO hostel_attendance_geofences(hostel_id,boundary,enabled,updated_by_user_id)
        VALUES($1,$2::jsonb,true,$3) ON CONFLICT(hostel_id) DO UPDATE SET boundary=EXCLUDED.boundary,enabled=true,updated_by_user_id=EXCLUDED.updated_by_user_id,updated_at=NOW()`,[id,JSON.stringify(patch.boundary),req.user.id]);
      await client.query('COMMIT');
      res.json({success:true,hostel:result.rows[0]});
    }catch(error){
      if(client)await client.query('ROLLBACK').catch(()=>{});
      res.status(error.status||500).json({error:error.status?error.message:'Could not update the hostel.'});
    }finally{if(client)client.release();}
  });
}
module.exports={normalizeProfilePatch,registerOwnerProfileRoutes};
